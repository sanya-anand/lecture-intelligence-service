#!/usr/bin/env python3
"""
Phase 0 Benchmark: faster-whisper GPU vs CPU performance comparison.

Runs three model configurations, each in an **isolated subprocess** so that
peak-memory measurements are not contaminated between runs:

  1. small model, GPU (float16)  — best quality, needs VRAM
  2. small model, CPU (int8)     — same model, quantised for CPU
  3. base  model, CPU (int8)     — smaller/faster fallback

Each subprocess follows this protocol:
  1. Load the model (timed separately).
  2. Warm-up transcription of the first clip (not timed — warms CUDA
     kernels, JIT, OS page cache, etc.).
  3. Timed transcription of every clip.

Memory metrics:
  - Peak RSS via resource.getrusage (kernel high-water mark, not a sample).
  - Peak GPU VRAM via pynvml sampled every 100 ms in a background thread.

Usage:
    python scripts/benchmark_whisper.py                           # orchestrator
    python scripts/benchmark_whisper.py --worker ... (internal)   # single run
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path


# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class BenchConfig:
    """One benchmark configuration to test."""
    model_size: str     # "small" or "base"
    device: str         # "cuda" or "cpu"
    compute_type: str   # "float16" or "int8"
    label: str          # human-readable label for reports

CONFIGS = [
    BenchConfig("small", "cuda", "float16", "GPU small (float16)"),
    BenchConfig("small", "cpu",  "int8",    "CPU small (int8)"),
    BenchConfig("base",  "cpu",  "int8",    "CPU base (int8)"),
]


# ═══════════════════════════════════════════════════════════════════════════
# GPU Memory Sampler — runs in a daemon thread inside the worker subprocess
# ═══════════════════════════════════════════════════════════════════════════

class GPUMemorySampler:
    """Sample GPU memory at regular intervals; track peak usage."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.1):
        self._device_index = device_index
        self._interval = interval_s
        self.peak_mb: float = 0.0
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        """Begin sampling.  Returns True if GPU is accessible."""
        try:
            import pynvml  # type: ignore[import-untyped]
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
            self._pynvml = pynvml
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            return True
        except Exception:
            return False

    def reset_peak(self) -> None:
        self.peak_mb = 0.0

    def _loop(self) -> None:
        while self._running:
            try:
                info = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                used = info.used / (1024 * 1024)
                if used > self.peak_mb:
                    self.peak_mb = used
            except Exception:
                break
            time.sleep(self._interval)

    def stop(self) -> float:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        return self.peak_mb


# ═══════════════════════════════════════════════════════════════════════════
# CUDA Diagnostics
# ═══════════════════════════════════════════════════════════════════════════

def _check_cuda_libraries() -> dict[str, dict]:
    """Probe for CUDA shared libraries in common WSL 2 paths."""
    libs = {
        "libcuda.so.1":    "CUDA driver — provided by the Windows NVIDIA "
                           "driver and mapped into WSL via /usr/lib/wsl/lib",
        "libcublas.so":    "cuBLAS — matrix multiplication, required by "
                           "CTranslate2 for GPU inference",
        "libcublasLt.so":  "cuBLAS Light — lightweight matrix ops",
        "libcudnn.so":     "cuDNN — deep-learning primitives (convolutions, "
                           "attention) used by CTranslate2",
    }
    search_dirs = [
        "/usr/lib/wsl/lib",
        "/usr/local/cuda/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ]
    results: dict[str, dict] = {}
    for lib_name, desc in libs.items():
        found_at: str | None = None
        for d in search_dirs:
            p = os.path.join(d, lib_name)
            if os.path.exists(p):
                found_at = p
                break
        if found_at is None:
            try:
                ctypes.CDLL(lib_name)
                found_at = "(loaded via default ld search path)"
            except OSError:
                pass
        results[lib_name] = {"desc": desc, "found": found_at is not None,
                             "path": found_at}
    return results


def diagnose_cuda_failure(error: Exception) -> str:
    """Return a human-readable diagnostic when CUDA init fails."""
    lines = [
        f"CUDA ERROR: {type(error).__name__}: {error}",
        "",
        "Checking for required CUDA libraries:",
    ]
    lib_status = _check_cuda_libraries()
    missing: list[str] = []
    for name, info in lib_status.items():
        mark = "✓" if info["found"] else "✗"
        loc = f"  ({info['path']})" if info["found"] else ""
        lines.append(f"  {mark} {name} — {info['desc']}{loc}")
        if not info["found"]:
            missing.append(name)
    lines.append("")

    if missing:
        lines.append("Missing libraries detected.  Common WSL 2 fixes:")
        if "libcuda.so.1" in missing:
            lines.append(
                "  • Update your Windows NVIDIA GPU driver.  WSL 2 does NOT\n"
                "    need a CUDA toolkit inside Linux — the Windows driver\n"
                "    exposes libcuda.so via /usr/lib/wsl/lib/."
            )
        if "libcublas.so" in missing or "libcudnn.so" in missing:
            lines.append(
                "  • These come from the CUDA toolkit or cuDNN packages.\n"
                "    Install via:  sudo apt install nvidia-cuda-toolkit\n"
                "    or add NVIDIA's apt repository for your CUDA version\n"
                "    and install libcudnn8."
            )
        lines.append("  • Verify: ls /usr/lib/wsl/lib/libcu*")
    else:
        lines.append(
            "All libraries found — the error is likely a CUDA version\n"
            "mismatch between the driver and the CTranslate2 build,\n"
            "or insufficient GPU memory for the requested model."
        )
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# Worker — runs ONE benchmark config in its own subprocess
# ═══════════════════════════════════════════════════════════════════════════

def _probe_audio_duration(path: str) -> float:
    """Return audio duration in seconds via ffprobe."""
    r = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    )
    return float(r.stdout.strip())


def run_worker(args: argparse.Namespace) -> None:
    """
    Load one model, warm up, then transcribe each audio clip with timing.
    Write a JSON result dict to --result-file.
    """
    model_size = args.model
    device = args.device
    compute_type = args.compute_type
    audio_paths: list[str] = args.audio
    result_file = args.result_file

    result: dict = {
        "config": {"model_size": model_size, "device": device,
                    "compute_type": compute_type},
        "model_load_time_s": None,
        "clips": [],
        "peak_ram_mb": None,
        "error": None,
        "cuda_diagnosis": None,
    }

    # Start GPU memory sampling (only meaningful for CUDA runs)
    gpu = GPUMemorySampler()
    gpu_ok = gpu.start() if device == "cuda" else False

    try:
        # --- 1. Load model (timed) ---
        print(f"\n  Loading faster-whisper '{model_size}' on {device} "
              f"({compute_type}) …")
        t0 = time.perf_counter()

        from faster_whisper import WhisperModel  # type: ignore[import-untyped]
        model = WhisperModel(model_size, device=device,
                             compute_type=compute_type)

        load_time = time.perf_counter() - t0
        result["model_load_time_s"] = round(load_time, 3)
        print(f"  Model loaded in {load_time:.2f}s")

        # --- 2. Warm-up run (first clip, not timed) ---
        print(f"  Warm-up transcription ({Path(audio_paths[0]).name}) …")
        segs, _ = model.transcribe(audio_paths[0], vad_filter=True,
                                   language=None)
        for _ in segs:  # consume the lazy generator
            pass
        print("  Warm-up done.")

        # --- 3. Timed runs ---
        for audio_path in audio_paths:
            clip_name = Path(audio_path).name
            audio_dur = _probe_audio_duration(audio_path)

            if gpu_ok:
                gpu.reset_peak()

            print(f"  Benchmarking {clip_name} ({audio_dur:.0f}s) …")
            t0 = time.perf_counter()

            segs, info = model.transcribe(audio_path, vad_filter=True,
                                          language=None)
            all_text_parts: list[str] = []
            seg_count = 0
            for seg in segs:
                all_text_parts.append(seg.text)
                seg_count += 1

            wall = time.perf_counter() - t0
            x_rt = audio_dur / wall if wall > 0 else 0

            clip_result: dict = {
                "clip": clip_name,
                "audio_duration_s": round(audio_dur, 2),
                "transcription_time_s": round(wall, 3),
                "x_realtime": round(x_rt, 2),
                "detected_language": getattr(info, "language", None),
                "language_probability": (
                    round(info.language_probability, 3)
                    if hasattr(info, "language_probability") else None
                ),
                "num_segments": seg_count,
                "transcript_preview": " ".join(all_text_parts)[:300].strip(),
            }
            if gpu_ok:
                clip_result["peak_gpu_mb"] = round(gpu.peak_mb, 1)

            result["clips"].append(clip_result)
            print(f"    {audio_dur:.0f}s audio → {wall:.1f}s wall "
                  f"({x_rt:.1f}× realtime)")

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        if device == "cuda":
            diag = diagnose_cuda_failure(exc)
            result["cuda_diagnosis"] = diag
            print(diag)
        else:
            print(f"  ERROR: {exc}")
    finally:
        if gpu_ok:
            gpu.stop()

        # Peak RSS — kernel high-water mark for this process (Linux: KB)
        peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["peak_ram_mb"] = round(peak_kb / 1024, 1)
        print(f"  Peak RSS: {result['peak_ram_mb']:.0f} MB")

        with open(result_file, "w") as f:
            json.dump(result, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════
# Orchestrator — spawns one subprocess per config, collects results
# ═══════════════════════════════════════════════════════════════════════════

def _collect_system_info() -> dict:
    """Gather hardware and library versions for the report header."""
    info: dict = {
        "date": datetime.now(tz=timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": "unknown",
        "ram_total_mb": 0,
    }

    # CPU model
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except FileNotFoundError:
        pass

    # Total RAM
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    info["ram_total_mb"] = round(int(line.split()[1]) / 1024, 1)
                    break
    except FileNotFoundError:
        pass

    # GPU info
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        )
        if r.returncode == 0:
            parts = r.stdout.strip().split(", ")
            info["gpu"] = parts[0]
            info["gpu_vram_mb"] = int(parts[1])
    except FileNotFoundError:
        info["gpu"] = "not available"

    # NVIDIA driver
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True,
        )
        if r.returncode == 0:
            info["nvidia_driver"] = r.stdout.strip()
    except FileNotFoundError:
        pass

    # Library versions (import in a try so the orchestrator doesn't need them)
    for mod, key in [("faster_whisper", "faster_whisper"),
                     ("ctranslate2", "ctranslate2")]:
        try:
            m = __import__(mod)
            info[key] = getattr(m, "__version__", "unknown")
        except ImportError:
            info[key] = "not installed"

    return info


def _format_markdown(sysinfo: dict, results: list[dict]) -> str:
    """Build a Markdown report from collected benchmark results."""
    gpu_label = sysinfo.get("gpu", "N/A")
    vram_label = sysinfo.get("gpu_vram_mb", "?")
    lines = [
        "# Phase 0 — faster-whisper Benchmark Results",
        "",
        f"**Date:** {sysinfo['date']}  ",
        f"**CPU:** {sysinfo.get('cpu', '?')}  ",
        f"**RAM:** {sysinfo.get('ram_total_mb', '?')} MB (WSL 2 limit)  ",
        f"**GPU:** {gpu_label} ({vram_label} MB VRAM)  ",
        f"**OS:** {sysinfo.get('platform', '?')}  ",
        f"**Python:** {sysinfo.get('python', '?')} — "
        f"faster-whisper {sysinfo.get('faster_whisper', '?')} — "
        f"CTranslate2 {sysinfo.get('ctranslate2', '?')} — "
        f"Driver {sysinfo.get('nvidia_driver', '?')}",
        "",
        "> **Laptop benchmark** — results specific to this hardware.",
        "",
        "## Model Load Time",
        "",
        "| Config | Load Time (s) |",
        "|--------|--------------|",
    ]
    for r in results:
        c = r["config"]
        label = f"{c['model_size']} {c['device']} ({c['compute_type']})"
        if r.get("error"):
            lines.append(f"| {label} | FAILED |")
        else:
            lines.append(f"| {label} | {r['model_load_time_s']:.2f} |")

    lines += [
        "",
        "## Transcription Performance",
        "",
        "| Config | Clip | Audio (s) | Wall (s) | × RT | "
        "Peak RAM (MB) | Peak GPU (MB) | Language |",
        "|--------|------|-----------|----------|------|"
        "---------------|---------------|----------|",
    ]
    for r in results:
        c = r["config"]
        label = f"{c['model_size']} {c['device']} ({c['compute_type']})"
        if r.get("error"):
            lines.append(f"| {label} | — | — | — | — | "
                         f"{r.get('peak_ram_mb', '—')} | — | "
                         f"FAILED |")
            continue
        for cl in r.get("clips", []):
            gpu_col = (f"{cl['peak_gpu_mb']:.0f}"
                       if "peak_gpu_mb" in cl else "N/A")
            lang = cl.get("detected_language", "?")
            prob = cl.get("language_probability")
            lang_col = (f"{lang} ({prob:.0%})" if prob is not None
                        else str(lang))
            lines.append(
                f"| {label} | {cl['clip']} | {cl['audio_duration_s']:.0f} | "
                f"{cl['transcription_time_s']:.1f} | "
                f"{cl['x_realtime']:.1f}× | "
                f"{r.get('peak_ram_mb', '—')} | {gpu_col} | {lang_col} |"
            )

    # Transcript previews
    lines += ["", "## Transcript Previews", ""]
    for r in results:
        if r.get("error"):
            continue
        c = r["config"]
        label = f"{c['model_size']} {c['device']} ({c['compute_type']})"
        for cl in r.get("clips", []):
            lines.append(f"### {label} — {cl['clip']}")
            lines.append(f"> {cl.get('transcript_preview', 'N/A')}")
            lines.append("")

    # Errors section
    errors = [r for r in results if r.get("error")]
    if errors:
        lines += ["## Errors", ""]
        for r in errors:
            c = r["config"]
            label = f"{c['model_size']} {c['device']} ({c['compute_type']})"
            lines.append(f"### {label}")
            lines.append(f"```\n{r['error']}\n```")
            if r.get("cuda_diagnosis"):
                lines.append(f"```\n{r['cuda_diagnosis']}\n```")
            lines.append("")

    return "\n".join(lines)


def run_orchestrator(audio_paths: list[str]) -> None:
    """Launch one subprocess per config, collect results, write reports."""
    banner = "Phase 0 — faster-whisper Benchmark"
    print(f"\n{'═' * 60}")
    print(f"  {banner}")
    print(f"{'═' * 60}")

    sysinfo = _collect_system_info()
    print(f"\n  CPU:    {sysinfo.get('cpu', '?')}")
    print(f"  RAM:    {sysinfo.get('ram_total_mb', '?')} MB")
    print(f"  GPU:    {sysinfo.get('gpu', 'N/A')}")
    print(f"  faster-whisper: {sysinfo.get('faster_whisper', '?')}")
    print(f"  CTranslate2:    {sysinfo.get('ctranslate2', '?')}")

    all_results: list[dict] = []

    for cfg in CONFIGS:
        print(f"\n{'─' * 60}")
        print(f"  Config: {cfg.label}")
        print(f"{'─' * 60}")

        fd, result_path = tempfile.mkstemp(suffix=".json", prefix="bench_")
        os.close(fd)

        cmd = [
            sys.executable, __file__,
            "--worker",
            "--model", cfg.model_size,
            "--device", cfg.device,
            "--compute-type", cfg.compute_type,
            "--result-file", result_path,
            "--audio", *audio_paths,
        ]

        try:
            subprocess.run(cmd, timeout=3600)  # 1 h safety timeout

            with open(result_path) as f:
                result = json.load(f)
            all_results.append(result)

        except subprocess.TimeoutExpired:
            all_results.append({
                "config": asdict(cfg), "clips": [],
                "error": "Subprocess timed out after 60 min",
            })
        except Exception as exc:
            all_results.append({
                "config": asdict(cfg), "clips": [],
                "error": f"Orchestrator error: {exc}",
            })
        finally:
            if os.path.exists(result_path):
                os.unlink(result_path)

    # --- Write results ---
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    full = {"metadata": sysinfo, "results": all_results}
    json_path = out_dir / "phase0_benchmark.json"
    with open(json_path, "w") as f:
        json.dump(full, f, indent=2)
    print(f"\n  JSON  → {json_path}")

    md = _format_markdown(sysinfo, all_results)
    md_path = out_dir / "phase0_benchmark.md"
    with open(md_path, "w") as f:
        f.write(md)
    print(f"  MD    → {md_path}")

    # Also print the table so it's visible in the terminal
    print(f"\n{md}")


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(description="Phase 0 faster-whisper benchmark")

    # Worker-mode flags (used by orchestrator when spawning subprocesses)
    p.add_argument("--worker", action="store_true",
                   help=argparse.SUPPRESS)
    p.add_argument("--model", type=str)
    p.add_argument("--device", type=str)
    p.add_argument("--compute-type", type=str)
    p.add_argument("--result-file", type=str)
    p.add_argument("--audio", nargs="+",
                   help="Audio file paths to benchmark")

    args = p.parse_args()

    if args.worker:
        # Subprocess: run a single benchmark, write JSON, exit.
        run_worker(args)
    else:
        # Orchestrator: find clips, spawn subprocesses, aggregate.
        if not args.audio:
            defaults = [
                "data/samples/english_10min.wav",
                "data/samples/hindi_10min.wav",
            ]
            args.audio = [p for p in defaults if os.path.exists(p)]
        if not args.audio:
            print("ERROR: No audio files found.  Run "
                  "scripts/download_test_audio.py first.")
            sys.exit(1)
        run_orchestrator(args.audio)


if __name__ == "__main__":
    main()

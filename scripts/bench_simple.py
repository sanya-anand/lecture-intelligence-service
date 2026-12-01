"""Phase 0: faster-whisper GPU vs CPU benchmark.

Each config runs in its own subprocess so peak memory is not shared.
Usage: python scripts/bench_simple.py data/samples/clip1.wav [more clips]
"""
import argparse
import json
import resource
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

CONFIGS = [
    ("small", "cuda", "float16"),
    ("small", "cpu", "int8"),
    ("base", "cpu", "int8"),
]


def run_worker(model_name, device, compute, clip, warmup):
    from faster_whisper import WhisperModel

    peak_vram = [0.0]
    stop = threading.Event()

    def sample_vram():
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            while not stop.is_set():
                used = pynvml.nvmlDeviceGetMemoryInfo(handle).used / 1024**2
                peak_vram[0] = max(peak_vram[0], used)
                time.sleep(0.2)
        except Exception:
            peak_vram[0] = -1.0  # VRAM not available

    if device == "cuda":
        threading.Thread(target=sample_vram, daemon=True).start()

    t0 = time.perf_counter()
    model = WhisperModel(model_name, device=device, compute_type=compute)
    load_s = time.perf_counter() - t0

    segments, _ = model.transcribe(warmup, beam_size=5, vad_filter=True)
    for _ in segments:  # warm-up run, result discarded
        pass

    t1 = time.perf_counter()
    segments, info = model.transcribe(clip, beam_size=5, vad_filter=True)
    words = sum(len(s.text.split()) for s in segments)  # consumes the generator
    transcribe_s = time.perf_counter() - t1
    stop.set()

    result = {
        "model": model_name, "device": device, "compute": compute,
        "clip": Path(clip).name, "language": info.language,
        "audio_s": round(info.duration, 1),
        "load_s": round(load_s, 1),
        "transcribe_s": round(transcribe_s, 1),
        "x_realtime": round(info.duration / transcribe_s, 2),
        "peak_ram_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "peak_vram_mb": round(peak_vram[0]),
        "words": words,
    }
    print("RESULT " + json.dumps(result))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--worker", nargs=3, metavar=("MODEL", "DEVICE", "COMPUTE"))
    ap.add_argument("--clip")
    ap.add_argument("--warmup")
    args = ap.parse_args()

    if args.worker:
        run_worker(*args.worker, args.clip, args.warmup)
        return

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for clip in args.clips:
            warm = str(Path(tmp) / "warmup.wav")
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-t", "20", "-i", clip,
                 "-ac", "1", "-ar", "16000", warm],
                check=True,
            )
            for model, device, compute in CONFIGS:
                print(f"Running {model}/{device}/{compute} on {Path(clip).name} ...", flush=True)
                proc = subprocess.run(
                    [sys.executable, __file__, "--worker", model, device, compute,
                     "--clip", clip, "--warmup", warm],
                    capture_output=True, text=True,
                )
                line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT ")), None)
                if line:
                    results.append(json.loads(line[7:]))
                else:
                    print("FAILED. Last error lines:")
                    print("\n".join(proc.stderr.strip().splitlines()[-15:]))

    Path("results").mkdir(exist_ok=True)
    Path("results/phase0_benchmark.json").write_text(json.dumps(results, indent=2))
    for r in results:
        print(r)


if __name__ == "__main__":
    main()

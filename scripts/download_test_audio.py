#!/usr/bin/env python3
"""
Download and prepare ~10-minute test audio clips for Phase 0 benchmarking.

Sources and Licenses
--------------------
English: LibriSpeech test-clean
  - Source recordings: LibriVox (Public Domain)
  - Dataset license: CC BY 4.0
  - Reference: Panayotov et al., "LibriSpeech: An ASR Corpus Based on
    Public Domain Audio Books", ICASSP 2015
  - URL: https://www.openslr.org/12/

Hindi: Google FLEURS hi_in
  - License: CC BY 4.0
  - Reference: Conneau et al., "FLEURS: Few-shot Learning Evaluation of
    Universal Representations of Speech", SLT 2023
  - URL: https://huggingface.co/datasets/google/fleurs

Both datasets are published for research use and freely redistributable
under their respective CC BY 4.0 licenses.

Usage:
    python scripts/download_test_audio.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TARGET_DURATION_S = 600  # ~10 minutes per clip
SAMPLE_RATE = 16_000     # Whisper expects 16 kHz
OUTPUT_DIR = Path("data/samples")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def save_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Save a numpy float array as mono 16-bit PCM WAV."""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32_767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit = 2 bytes
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def probe_duration(wav_path: Path) -> float:
    """Return duration in seconds via ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(wav_path)],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


def download_and_concat(
    dataset_id: str,
    config_name: str | None,
    split: str,
    output_path: Path,
    label: str,
) -> float:
    """
    Stream audio samples from a HuggingFace dataset, save each as a
    temporary WAV, then concatenate into one ~10-minute clip with FFmpeg.

    Returns the final clip duration in seconds.
    """
    # Import here so the rest of the script doesn't need datasets installed
    from datasets import load_dataset  # type: ignore[import-untyped]

    print(f"\n{'─' * 55}")
    print(f"  {label}")
    print(f"  Dataset: {dataset_id}  config={config_name}  split={split}")
    print(f"{'─' * 55}")

    kwargs: dict = {"path": dataset_id, "split": split, "streaming": True,
                    "trust_remote_code": True}
    if config_name:
        kwargs["name"] = config_name

    ds = load_dataset(**kwargs)

    with tempfile.TemporaryDirectory(prefix="lis_audio_") as tmp_dir:
        tmp = Path(tmp_dir)
        total_s = 0.0
        clip_paths: list[Path] = []

        for i, sample in enumerate(ds):
            if total_s >= TARGET_DURATION_S:
                break

            audio = sample["audio"]
            array = np.asarray(audio["array"], dtype=np.float32)
            sr: int = audio["sampling_rate"]

            # Resample to 16 kHz if the source rate differs
            if sr != SAMPLE_RATE:
                new_len = int(len(array) * SAMPLE_RATE / sr)
                array = np.interp(
                    np.linspace(0, len(array) - 1, new_len),
                    np.arange(len(array)),
                    array,
                ).astype(np.float32)

            duration = len(array) / SAMPLE_RATE
            total_s += duration

            clip_path = tmp / f"clip_{i:05d}.wav"
            save_wav(clip_path, array, SAMPLE_RATE)
            clip_paths.append(clip_path)

            if (i + 1) % 50 == 0:
                print(f"    {i + 1} clips, {total_s:.0f}s / {TARGET_DURATION_S}s")

        print(f"  Collected {len(clip_paths)} clips, total {total_s:.0f}s")

        # --- Concatenate with FFmpeg ---
        list_file = tmp / "concat.txt"
        with open(list_file, "w") as f:
            for p in clip_paths:
                # FFmpeg concat demuxer format
                f.write(f"file '{p}'\n")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0",
            "-i", str(list_file),
            "-ar", str(SAMPLE_RATE),
            "-ac", "1",
            "-acodec", "pcm_s16le",
            str(output_path),
        ]
        subprocess.run(cmd, check=True)

    final_dur = probe_duration(output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"  ✓ {output_path}  ({final_dur:.1f}s, {size_mb:.1f} MB)")
    return final_dur


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 55)
    print("  Test Audio Download for Phase 0 Benchmark")
    print("=" * 55)

    # --- English: LibriSpeech test-clean (CC BY 4.0 / Public Domain) ---
    en_path = OUTPUT_DIR / "english_10min.wav"
    if en_path.exists():
        dur = probe_duration(en_path)
        print(f"\n  {en_path} already exists ({dur:.0f}s), skipping.")
    else:
        download_and_concat(
            dataset_id="librispeech_asr",
            config_name="clean",
            split="test",
            output_path=en_path,
            label="English  (LibriSpeech test-clean, CC BY 4.0 / Public Domain)",
        )

    # --- Hindi: Google FLEURS hi_in (CC BY 4.0) ---
    hi_path = OUTPUT_DIR / "hindi_10min.wav"
    if hi_path.exists():
        dur = probe_duration(hi_path)
        print(f"\n  {hi_path} already exists ({dur:.0f}s), skipping.")
    else:
        download_and_concat(
            dataset_id="google/fleurs",
            config_name="hi_in",
            split="test",
            output_path=hi_path,
            label="Hindi  (Google FLEURS hi_in, CC BY 4.0)",
        )

    print(f"\n{'=' * 55}")
    print("  Done — audio clips ready in data/samples/")
    print("=" * 55)


if __name__ == "__main__":
    main()

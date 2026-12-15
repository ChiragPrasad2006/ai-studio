"""Isolated Qwen3-TTS GPU runner executed inside ComfyUI\\.venv.

Loads Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice (or 1.7B-Base in --mode clone)
with device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa",
synthesizes all beats, reports peak VRAM and generation time, and exits so
Windows guarantees 100% VRAM/RAM cleanup.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = STUDIO_ROOT / ".cache"
for _sub in ("hf", "torch", "tmp"):
    (CACHE_ROOT / _sub).mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(CACHE_ROOT / "hf")
os.environ["TORCH_HOME"] = str(CACHE_ROOT / "torch")
os.environ["TMPDIR"] = str(CACHE_ROOT / "tmp")
os.environ["TEMP"] = str(CACHE_ROOT / "tmp")
os.environ["TMP"] = str(CACHE_ROOT / "tmp")

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated Qwen3-TTS GPU runner")
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--mode", choices=["custom", "clone"], default="custom")
    parser.add_argument("--speaker", default="Ryan")
    args = parser.parse_args()

    payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    beats: list[dict[str, Any]] = payload["beats"]
    beats_dir = Path(payload["beats_dir"])
    beats_dir.mkdir(parents=True, exist_ok=True)

    mode = str(payload.get("mode") or args.mode)
    default_speaker = str(payload.get("speaker") or args.speaker)
    ref_audio = payload.get("ref_audio_path")
    ref_text = payload.get("ref_text")

    if mode == "clone" and ref_audio and Path(ref_audio).exists():
        model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    else:
        mode = "custom"
        model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"

    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model = Qwen3TTSModel.from_pretrained(
        model_id,
        device_map="cuda",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    results: list[dict[str, Any]] = []
    for i, beat in enumerate(beats):
        idx = int(beat.get("shot_index", i))
        text = str(beat["text"]).strip()
        instruct = str(beat.get("instruct") or "").strip()
        speaker = str(beat.get("speaker") or default_speaker)
        language = str(beat.get("language") or "English")
        out_wav = beats_dir / f"beat_{idx:03d}.wav"

        if mode == "clone":
            wavs, sr = model.generate_voice_clone(
                text=text,
                language=language,
                ref_audio=str(ref_audio),
                ref_text=str(ref_text or ""),
            )
        else:
            kwargs: dict[str, Any] = {
                "text": text,
                "language": language,
                "speaker": speaker,
            }
            if instruct:
                kwargs["instruct"] = instruct
            wavs, sr = model.generate_custom_voice(**kwargs)

        sf.write(str(out_wav), wavs[0], sr)
        results.append({
            "shot_index": idx,
            "text": text,
            "instruct": instruct,
            "wav_path": str(out_wav),
        })

    elapsed_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    out_payload = {
        "model_id": model_id,
        "mode": mode,
        "elapsed_sec": elapsed_sec,
        "peak_vram_mb": peak_vram_mb,
        "beats": results,
    }
    Path(args.output_json).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

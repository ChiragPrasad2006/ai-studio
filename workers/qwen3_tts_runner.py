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

if __package__ in (None, ""):
    sys.path.insert(0, str(STUDIO_ROOT))

from workers.voice_audio import BASE_MODEL, TEMPERATURE, pronounce_years, voice_reference


def model_source(model_id):
    """Prefer the complete local snapshot so cached episodes need no Hub requests."""
    repo = CACHE_ROOT / "hf/hub" / ("models--" + model_id.replace("/", "--"))
    ref = repo / "refs/main"
    if ref.is_file():
        revision = ref.read_text(encoding="ascii").strip()
        if len(revision) == 40 and all(c in "0123456789abcdef" for c in revision):
            snapshot = repo / "snapshots" / revision
            files = (
                "config.json", "generation_config.json", "model.safetensors",
                "tokenizer_config.json", "vocab.json", "merges.txt", "preprocessor_config.json",
                "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors",
                "speech_tokenizer/preprocessor_config.json",
            )
            if all((snapshot / name).is_file() for name in files):
                return str(snapshot)
    return model_id


def synthesize(payload, mode_arg="clone", speaker_arg="Ryan"):
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    beats: list[dict[str, Any]] = payload["beats"]
    beats_dir = Path(payload["beats_dir"])
    beats_dir.mkdir(parents=True, exist_ok=True)
    requested_mode = str(payload.get("mode") or mode_arg)
    default_speaker = str(payload.get("speaker") or speaker_arg)
    model_id, ref_audio, ref_text, warning = voice_reference(
        requested_mode, payload.get("ref_audio_path"), payload.get("ref_text")
    )
    mode = "clone" if model_id == BASE_MODEL else "custom"

    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    model = Qwen3TTSModel.from_pretrained(
        model_source(model_id),
        device_map="cuda",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    clone_prompt = (
        model.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text)
        if mode == "clone"
        else None
    )

    results: list[dict[str, Any]] = []
    for i, beat in enumerate(beats):
        idx = int(beat.get("shot_index", i))
        text = str(beat["text"]).strip()
        spoken_text = pronounce_years(text)
        instruct = str(beat.get("instruct") or "").strip()
        language = str(beat.get("language") or "English")
        out_wav = beats_dir / f"beat_{idx:03d}.wav"

        if mode == "clone":
            wavs, sr = model.generate_voice_clone(
                text=spoken_text,
                language=language,
                voice_clone_prompt=clone_prompt,
                temperature=TEMPERATURE,
            )
        else:
            wavs, sr = model.generate_custom_voice(
                text=spoken_text,
                language=language,
                speaker=str(beat.get("speaker") or default_speaker),
                instruct=instruct or None,
                temperature=TEMPERATURE,
            )

        sf.write(str(out_wav), wavs[0], sr)
        results.append({
            "shot_index": idx,
            "text": text,
            "instruct": instruct if mode == "custom" else "",
            "wav_path": str(out_wav),
        })

    return {
        "model_id": model_id,
        "mode": mode,
        "warning": warning,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "beats": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated Qwen3-TTS GPU runner")
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--mode", choices=["custom", "clone"], default="clone")
    parser.add_argument("--speaker", default="Ryan")
    args = parser.parse_args()

    payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    out_payload = synthesize(payload, args.mode, args.speaker)
    Path(args.output_json).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

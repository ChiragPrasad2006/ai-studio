"""Standalone Cloud Text-to-Image (T2I) batch worker for 9:16 keyframes.

Generates photorealistic 9:16 starting keyframes using the Google GenAI SDK
(Nano Banana / Gemini Image Generation) reading GEMINI_API_KEY from the project .env,
with a --manual-fallback mode that accepts manually dropped PNGs in
episodes/<id>/keyframes_in/shot_XXX.png.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = STUDIO_ROOT / ".cache"
for _sub in ("hf", "torch", "pip", "uv", "tmp"):
    (CACHE_ROOT / _sub).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(CACHE_ROOT / "tmp"))
os.environ.setdefault("TEMP", str(CACHE_ROOT / "tmp"))
os.environ.setdefault("TMP", str(CACHE_ROOT / "tmp"))

from dotenv import load_dotenv
from PIL import Image

DEFAULT_MODEL = "gemini-2.5-flash-image"
PHOTOREAL_SUFFIX = (
    "Vertical 9:16 portrait composition, 35mm photorealistic cinematography, "
    "natural skin texture, realistic lighting, shallow depth of field, no text, no watermarks."
)


def _generate_gemini_image(client: Any, model: str, prompt: str) -> Image.Image:
    """Generate a 9:16 image via google-genai (Gemini image or Imagen model)."""
    from google.genai import types

    full_prompt = f"{prompt.strip()}. {PHOTOREAL_SUFFIX}"
    if model.startswith("imagen-"):
        resp = client.models.generate_images(
            model=model,
            prompt=full_prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
                aspect_ratio="9:16",
                output_mime_type="image/png",
            ),
        )
        if not resp.generated_images:
            raise RuntimeError(f"Imagen model {model} returned no images.")
        img_bytes = resp.generated_images[0].image.image_bytes
        return Image.open(io.BytesIO(img_bytes)).convert("RGB")

    resp = client.models.generate_content(
        model=model,
        contents=full_prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio="9:16"),
        ),
    )
    for cand in getattr(resp, "candidates", []) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", []) or []:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                return Image.open(io.BytesIO(inline.data)).convert("RGB")
    raise RuntimeError(f"Gemini image model {model} returned no image data.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Cloud T2I 9:16 keyframe batch worker")
    parser.add_argument("--input-json", required=True, help="Path to batch shot-list JSON")
    parser.add_argument("--output-json", required=True, help="Path to write keyframe results JSON")
    parser.add_argument(
        "--manual-fallback",
        action="store_true",
        help="Accept manually dropped PNGs in episodes/<id>/keyframes_in/ without calling Gemini API",
    )
    parser.add_argument("--model", default=None, help=f"Override Gemini image model (default: {DEFAULT_MODEL})")
    args = parser.parse_args()

    load_dotenv(STUDIO_ROOT / ".env")

    payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    episode_id: str = payload["episode_id"]
    shots: list[dict[str, Any]] = payload["shots"]
    out_dir = Path(payload.get("output_dir") or (STUDIO_ROOT / "episodes" / episode_id / "keyframes_in"))
    out_dir.mkdir(parents=True, exist_ok=True)

    manual_fallback = bool(args.manual_fallback or payload.get("manual_fallback", False))
    model = args.model or payload.get("model") or os.environ.get("GEMINI_IMAGE_MODEL", DEFAULT_MODEL)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    client = None
    if not manual_fallback:
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing in the project .env file (or environment). "
                "Add GEMINI_API_KEY or pass --manual-fallback with PNGs in keyframes_in/."
            )
        from google import genai

        client = genai.Client(api_key=api_key)

    results: list[dict[str, Any]] = []
    for i, shot in enumerate(shots):
        shot_idx = int(shot.get("shot_index", i))
        prompt = str(shot.get("prompt", "")).strip()
        target_png = out_dir / f"shot_{shot_idx:03d}.png"

        if manual_fallback:
            if not target_png.exists():
                raise FileNotFoundError(
                    f"Manual fallback enabled, but keyframe not found: {target_png}"
                )
            with Image.open(target_png) as im:
                w, h = im.size
            source = "manual"
        else:
            if not prompt:
                raise ValueError(f"Shot {shot_idx} is missing a prompt.")
            img = _generate_gemini_image(client, model, prompt)
            img.save(target_png, format="PNG")
            w, h = img.size
            source = model

        results.append({
            "shot_index": shot_idx,
            "keyframe_path": str(target_png),
            "width": w,
            "height": h,
            "source": source,
            "prompt": prompt,
        })

    out_payload = {
        "episode_id": episode_id,
        "output_dir": str(out_dir),
        "manual_fallback": manual_fallback,
        "keyframes": results,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "count": len(results), "output_json": args.output_json}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

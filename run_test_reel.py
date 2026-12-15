import asyncio
import json
from pathlib import Path
import mcp_studio_server as studio

EPISODE_ID = "test_reel_01"
FRAMES_PER_CLIP = 81  # ~3.4s @ 24fps (~6 min/clip). Change to 121 for 5.0s (~9-10 min/clip).
SPEAKER = "Ryan"      # Qwen3-TTS CustomVoice male speaker


def _unwrap(tool):
    """Handle both raw async functions and FastMCP FunctionTool wrappers."""
    return getattr(tool, "fn", tool)


async def main():
    ep_dir = Path(__file__).resolve().parent / "episodes" / EPISODE_ID
    storyboard = json.loads((ep_dir / "storyboard.json").read_text(encoding="utf-8"))
    beats_raw = storyboard["beats"]

    # 1. PHASE 1: Qwen3-TTS Narration (Audio-First)
    narration_wav = ep_dir / "audio" / "narration.wav"
    srt_path = ep_dir / "audio" / "captions.srt"

    if narration_wav.exists() and srt_path.exists():
        print(f"[SKIP] Phase 1 already exists: {narration_wav}")
    else:
        print("=== PHASE 1: Running Qwen3-TTS Narration Batch ===")
        tts_beats = [
            {
                "shot_index": b["shot_index"],
                "text": b["text"],
                "instruct": b["instruct"],
            }
            for b in beats_raw
        ]
        tts_fn = _unwrap(studio.generate_narration_batch)
        tts_res = await tts_fn(
            episode_id=EPISODE_ID,
            beats=tts_beats,
            backend="qwen3",
            mode="custom",
            speaker=SPEAKER,
        )
        print("Phase 1 Complete:", json.dumps(tts_res, indent=2))
        narration_wav = Path(tts_res.get("narration_wav", narration_wav))
        srt_path = Path(tts_res.get("srt_path", srt_path))

    # 2. PHASE 2: Wan 2.2 I2V Batch (8 Keyframes -> 8 MP4 Clips)
    clips_dir = ep_dir / "clips"
    existing_clips = sorted(clips_dir.glob("shot_*.mp4")) if clips_dir.exists() else []

    if len(existing_clips) == len(beats_raw):
        print(f"[SKIP] Phase 2 already has {len(existing_clips)} clips in {clips_dir}")
        clip_paths = [str(p) for p in existing_clips]
    else:
        print(f"=== PHASE 2: Running Wan 2.2 I2V Batch ({len(beats_raw)} shots @ {FRAMES_PER_CLIP} frames) ===")
        shots = [
            {
                "shot_index": b["shot_index"],
                "prompt": b["i2v_prompt"],
                "ref_image_path": b["ref_image"],
                "ref_image": b["ref_image"],
                "image_path": b["ref_image"],
                "frames": FRAMES_PER_CLIP,
            }
            for b in beats_raw
        ]
        i2v_fn = _unwrap(studio.generate_i2v_batch)
        i2v_res = await i2v_fn(episode_id=EPISODE_ID, shots=shots)
        print("Phase 2 Complete:", json.dumps(i2v_res, indent=2))

        # Collect clip paths in shot order
        clip_paths = [str(p) for p in sorted(clips_dir.glob("shot_*.mp4"))]

    # 3. PHASE 3: FFmpeg Assembly + .fcpxml Export
    print("=== PHASE 3: Assembling Final Horror Short ===")
    assemble_fn = _unwrap(studio.assemble_short)
    asm_res = await assemble_fn(
        episode_id=EPISODE_ID,
        clip_paths=clip_paths,
        narration_wav=str(narration_wav),
        srt_path=str(srt_path),
        bgm_path=None,  # Optional: pass a path to a dark ambient drone .mp3/.wav
        style=storyboard.get("style", "horror"),
    )
    print("\n=== DONE! ===")
    print(json.dumps(asm_res, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
"""Offline fixtures with real, probeable media. No model, network, UI or account access."""

from pathlib import Path
import shutil
import wave
from PIL import Image

from .schemas import Metadata, Scene, Topic
from .stages.stage_codex_resolve import burn_captions, probe_export


def produce(ctx, ep, stage):
    folder = ctx.folder
    town = ep.story_lane == "original_format"
    if stage == "RESEARCH_DONE":
        ep.topics_verified = [
            Topic(
                title="Offline reel",
                summary="Synthetic test pattern",
                lane=ep.story_lane,
                corroboration_tier="format_inspiration" if town else "primary",
                primary_sources=[] if town else ["https://example.invalid/test"],
            )
        ]
    elif stage == "SCRIPT_DONE":
        ep.characters = ["An origami boat"]
        ep.selected_topic = ep.topics_verified[0].title
        ep.publish_metadata = Metadata(title="Offline test", hashtags=["#test"])
        ep.scenes = [
            Scene(
                idx=i,
                phase="Opening",
                bg_prompt="Blue",
                image_prompt="Boat",
                motion_prompt="Drift",
                voice_line="Test",
            )
            for i in range(1, 6 if town else 2)
        ]
    elif stage == "ASSETS_DONE":
        (folder / "assets").mkdir(exist_ok=True)
        ep.character_sheet = "assets/characters.png"
        for scene in ep.scenes:
            scene.bg_path = "assets/bg_001.png"
            scene.keyframe_path = f"assets/keyframe_{scene.idx:03d}.png"
        for path in (ep.character_sheet, "assets/bg_001.png", *(s.keyframe_path for s in ep.scenes)):
            Image.new("RGB", (720, 1280), "navy").save(folder / path)
    elif stage == "AUDIO_DONE":
        (folder / "audio").mkdir(exist_ok=True)
        seconds = 10 if town else 16
        for scene in ep.scenes:
            scene.audio_path, scene.duration_sec = f"audio/s{scene.idx:03d}.wav", float(seconds)
        for path, length in [("audio/narration.wav", seconds * len(ep.scenes)),
                             *((s.audio_path, seconds) for s in ep.scenes)]:
            with wave.open(str(folder / path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(bytes(16000 * 2 * length))
        ep.captions_srt = "audio/words.srt"
        (folder / ep.captions_srt).write_text(
            "1\n00:00:00,000 --> 00:00:01,000\nTest\n", encoding="utf-8"
        )
    elif stage == "VIDEO_DONE":
        (folder / "clips").mkdir(exist_ok=True)
        scene = ep.scenes[0]
        scene.clip_path = "clips/s001.mp4"
        ctx.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=navy:s=1080x1920:r=5:d={scene.duration_sec}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-threads",
                "2",
                folder / scene.clip_path,
            ]
        )
        for extra in ep.scenes[1:]:
            extra.clip_path = f"clips/s{extra.idx:03d}.mp4"
            shutil.copyfile(folder / scene.clip_path, folder / extra.clip_path)
    elif stage == "EDIT_DONE":
        (folder / "exports").mkdir(exist_ok=True)
        ep.final_mp4 = f"exports/{ep.episode_id}_short.mp4"
        path = Path(folder, ep.final_mp4)
        intermediate = path.with_suffix(".edit.mp4")
        ctx.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-stream_loop",
                str(len(ep.scenes) - 1),
                "-i",
                folder / ep.scenes[0].clip_path,
                "-i",
                folder / "audio/narration.wav",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                intermediate,
            ]
        )
        burn_captions(ctx, intermediate, path.with_suffix(".new.mp4"))
        path.with_suffix(".new.mp4").replace(path)
        ep.duration_sec = probe_export(ctx, path)

"""Stage completion seals both the consumed manifest fields and the validated files."""

import hashlib
import json
from pathlib import Path

from .runtime import save

ORDER = (
    "RESEARCH_DONE",
    "SCRIPT_DONE",
    "ASSETS_DONE",
    "AUDIO_DONE",
    "VIDEO_DONE",
    "EDIT_DONE",
)


def snapshot(ep, stage):
    if stage == "RESEARCH_DONE":
        return [t.model_dump() for t in ep.topics_verified], ["topics_verified.json"]
    if stage == "SCRIPT_DONE":
        return {
            **({"series": [ep.series_slug, ep.part_idx, ep.total_parts]} if ep.series_slug else {}),
            "selected_topic": ep.selected_topic,
            "characters": ep.characters,
            "gemini_marker": ep.gemini_marker,
            "publish_metadata": ep.publish_metadata.model_dump(),
            "scenes": [
                s.model_dump(
                    include={
                        "idx",
                        "phase",
                        "bg_prompt",
                        "image_prompt",
                        "motion_prompt",
                        "voice_line",
                    }
                )
                for s in ep.scenes
            ],
        }, ["script.json"]
    if stage == "ASSETS_DONE":
        return None, [
            ep.character_sheet,
            *(p for s in ep.scenes for p in (s.bg_path, s.keyframe_path) if p),
        ]
    if stage == "AUDIO_DONE":
        return [s.duration_sec for s in ep.scenes], [
            ep.captions_srt,
            "audio/narration.wav",
            *(s.audio_path for s in ep.scenes),
        ]
    if stage == "VIDEO_DONE":
        return None, [s.clip_path for s in ep.scenes]
    return ep.duration_sec, [ep.final_mp4]


def fingerprint(ctx, ep, stage, *, write=False):
    data, paths = snapshot(ep, stage)
    if write and stage in ORDER[:2]:
        save(ctx.folder / paths[0], data)
    hashes = {
        "manifest": hashlib.sha256(
            json.dumps([data, paths], sort_keys=True).encode()
        ).hexdigest()
    }
    for name in paths:
        path = ctx.folder / name
        if (
            not name
            or Path(name).is_absolute()
            or not path.resolve().is_relative_to(ctx.folder.resolve())
            or path.is_symlink()
            or not path.is_file()
            or not path.stat().st_size
        ):
            raise ValueError("Missing or unsafe artifact")
        with path.open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


def first_incomplete(ctx, ep):
    for i, stage in enumerate(ORDER):
        if stage not in ep.checkpoints:
            return i
        try:
            if fingerprint(ctx, ep, stage) != ep.checkpoints[stage]:
                return i
        except (ValueError, OSError, AttributeError):
            return i
    return len(ORDER)

"""Manual edits may replace only the PNG bytes in a sealed Stage 3 manifest."""

import os

from PIL import Image

from .checkpoints import ORDER, fingerprint, snapshot


def instructions(ctx, ep):
    _, names = snapshot(ep, "ASSETS_DONE")
    has_bg = any(s.bg_path for s in ep.scenes)
    if ep.story_lane == "original_format" and not has_bg:
        expected = [
            "assets/characters.png",
            *(f"assets/keyframe_{i:03d}.png" for i in range(1, len(ep.scenes) + 1)),
        ]
    else:
        phases = {}
        expected = ["assets/characters.png"]
        for i, scene in enumerate(ep.scenes, 1):
            expected.extend([
                phases.setdefault(scene.phase, f"assets/bg_{i:03d}.png"),
                f"assets/keyframe_{i:03d}.png",
            ])
    if names != expected or not ep.scenes:
        raise ValueError("Unexpected Gemini asset list")
    return {
        "episode_id": ep.episode_id,
        "folder": str(ctx.folder / "assets") + "\\",
        "filenames": list(dict.fromkeys(name.removeprefix("assets/") for name in names)),
        "resume_command": rf".\.venv\Scripts\python.exe -m pipeline.runner --manual --resume {ep.episode_id} --assets-cleaned",
    }


def notify(ctx, ep):
    notice = instructions(ctx, ep)
    print("Remove the stars manually. Overwrite these RGB PNGs in place:")
    print(notice["folder"], *notice["filenames"], notice["resume_command"], sep="\n")
    ctx.post("/api/studio/asset-cleanup", notice, timeout=30)


def reseal(ctx, ep):
    for stage in ORDER[:2]:
        if fingerprint(ctx, ep, stage) != ep.checkpoints.get(stage):
            raise PermissionError("Research or script changed during cleanup")
    folder = ctx.folder / "assets"
    if folder.resolve() != folder.absolute():
        raise PermissionError("Unsafe asset folder")
    for name in instructions(ctx, ep)["filenames"]:
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.resolve() != path.absolute():
            raise ValueError("Missing or unsafe asset")
        with Image.open(path) as image:
            if image.format != "PNG" or min(image.size) < 720:
                raise ValueError("Expected RGB PNG of at least 720 pixels on both axes")
            if image.mode == "RGBA":
                image.load()
                alpha_min, _ = image.getchannel("A").getextrema()
                if alpha_min < 255:
                    raise ValueError(
                        "Expected opaque PNG (alpha channel contains transparency)"
                    )
                flattened = image.convert("RGB")
                needs_flatten = True
            elif image.mode == "RGB":
                image.verify()
                needs_flatten = False
            else:
                raise ValueError("Expected RGB PNG of at least 720 pixels on both axes")
        if needs_flatten:
            tmp = path.with_suffix(".rgb.tmp")
            flattened.save(tmp, format="PNG")
            os.replace(tmp, path)
        else:
            with Image.open(path) as image:
                image.load()
    fresh = fingerprint(ctx, ep, "ASSETS_DONE")
    if fresh["manifest"] != ep.checkpoints["ASSETS_DONE"]["manifest"]:
        raise PermissionError("Asset list changed during cleanup")
    ep.checkpoints["ASSETS_DONE"] = fresh
    for stage in ORDER[3:]:
        ep.checkpoints.pop(stage, None)
    ep.stage = "ASSETS_DONE"

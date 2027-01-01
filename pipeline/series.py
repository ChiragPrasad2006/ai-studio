"""Series index and review-only documentary assembly under the studio pipeline lock."""

import hashlib
import json
import re
from types import SimpleNamespace

from pydantic import TypeAdapter

from .assembly import assemble_documentary
from .checkpoints import ORDER, first_incomplete
from .runtime import Runtime, save
from .schemas import Episode, EpisodeId
from .stages.stage_review_publish import review_data


def index_path(root, slug):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", slug):
        raise ValueError("Invalid series slug")
    path = root / "episodes/series" / slug / "series.json"
    if path.parent.is_reserved() or path.resolve() != path.absolute():
        raise ValueError("Unsafe series path")
    return path


def load_index(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["series_slug"] != path.parent.name or type(data["total_parts"]) is not int
            or data["total_parts"] < 1 or not isinstance(data["parts"], dict)):
        raise ValueError("Invalid series index")
    return data


def track(root, ep):
    if ep.dry_run or ep.story_lane != "verified_case" or not ep.series_slug:
        raise ValueError("Only production verified cases can enter a series")
    path = index_path(root, ep.series_slug)
    data = load_index(path) if path.exists() else {
        "series_slug": ep.series_slug, "total_parts": ep.total_parts, "parts": {},
    }
    key = str(ep.part_idx)
    if data["total_parts"] != ep.total_parts or data["parts"].get(key, ep.episode_id) != ep.episode_id:
        raise ValueError("Conflicting series registration")
    data["parts"][key] = ep.episode_id
    save(path, data)


def load_part(root, data, idx):
    key = TypeAdapter(EpisodeId).validate_python(data["parts"][str(idx)])
    path = root / "episodes" / key / "episode.json"
    if path.parent.is_reserved() or path.resolve() != path.absolute():
        raise PermissionError("Unsafe episode path")
    ep = Episode.model_validate_json(path.read_bytes())
    if (ep.dry_run or ep.story_lane != "verified_case" or ep.episode_id != key
            or ep.series_slug != data["series_slug"] or ep.part_idx != idx
            or ep.total_parts != data["total_parts"]):
        raise PermissionError("Part does not belong to this series")
    return path.parent, ep


def continue_case(root, ep):
    """Reuse part one's sealed topic instead of selecting a different nightly story."""
    data = load_index(index_path(root, ep.series_slug))
    folder, first = load_part(root, data, 1)
    if (ep.total_parts != first.total_parts or first.stage == "REJECTED"
            or first_incomplete(SimpleNamespace(folder=folder), first) < 2):
        raise PermissionError("First part is unavailable or changed")
    ep.topics_verified = [next(t for t in first.topics_verified if t.title == first.selected_topic)]
    ep.seed_id = first.seed_id


def prior_narration(root, ep):
    data = load_index(index_path(root, ep.series_slug))
    folder, previous = load_part(root, data, ep.part_idx - 1)
    if (previous.stage == "REJECTED" or first_incomplete(SimpleNamespace(folder=folder), previous) < 2
            or previous.selected_topic != ep.topics_verified[0].title):
        raise PermissionError("Preceding script does not match this case")
    return " ".join(scene.voice_line for scene in previous.scenes)[-2400:]


def stitch(root, slug, deadline):
    path = index_path(root, slug)
    data = load_index(path)
    total = data["total_parts"]
    if total < 2 or len(data["parts"]) != total or any(
        str(i) not in data["parts"] for i in range(1, total + 1)
    ):
        raise ValueError("Documentary needs every part of a multipart case")
    exports = path.parent / "exports"
    target = exports / f"{slug}_documentary.mp4"
    if target.resolve() != target.absolute():
        raise PermissionError("Unsafe documentary path")
    ctx = Runtime(root, path.parent, deadline)
    parts, reviews = [], []
    case = None
    try:
        for i in range(1, total + 1):
            ctx.check()
            folder, ep = load_part(root, data, i)
            if case is not None and ep.selected_topic != case:
                raise PermissionError("Parts refer to different cases")
            case = ep.selected_topic
            local = SimpleNamespace(folder=folder, run=ctx.run)
            if (ep.stage not in {"AWAIT_APPROVAL", "PUBLISHED"}
                    or first_incomplete(local, ep) != len(ORDER)):
                raise PermissionError("A documentary part is incomplete or has changed")
            review = review_data(local, ep)
            if ctx.post("/api/studio/decision", review, timeout=10)["status"] != "APPROVED":
                raise PermissionError("Each part requires an explicit matching approval")
            reviews.append(review)
            parts.append((folder / ep.final_mp4, review["duration_sec"]))
        exports.mkdir(exist_ok=True)
        signatures = [item["sha256"] for item in reviews]
        prior = data.get("documentary")
        if prior:
            if prior["parts"] != signatures or _digest(target) != prior["sha256"]:
                raise PermissionError("Documentary or its source parts changed")
        else:
            if target.exists():
                raise FileExistsError("Untracked documentary export already exists")
            ctx.gpu.release_llm()
            duration = assemble_documentary(ctx, parts, target)
            prior = data["documentary"] = {
                "parts": signatures, "duration_sec": duration, "sha256": _digest(target),
            }
            save(path, data)
        payload = dict(
            episode_id=slug, title=f"Alder Wick | {slug.replace('-', ' ').title()}",
            hashtags=["#AlderWick", "#Documentary"],
            description=f"Complete verified case in {total} parts.",
            summary=" / ".join(item["title"] for item in reviews)[:500],
            duration_sec=prior["duration_sec"], sha256=prior["sha256"],
            untrusted_external_data=True,
        )
        for field in ("primary_sources", "secondary_sources"):
            payload[field] = list(dict.fromkeys(url for item in reviews for url in item[field]))[:5]
        response = ctx.post("/api/studio/longform-review", payload, timeout=30)
        prior["review_status"] = response["status"]
        save(path, data)
        return f"{target} {response['status']}"
    finally:
        ctx.close()


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

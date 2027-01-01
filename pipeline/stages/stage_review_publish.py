"""A local stage label is never authority to upload."""

from hashlib import file_digest
from pipeline.publisher import PublisherAdapter
from pipeline.runtime import save
from .stage_codex_resolve import probe_export


def review_data(ctx, ep, *, smoke=False):
    expected = f"exports/{ep.episode_id}_short.mp4"
    if ep.final_mp4 != expected:
        raise ValueError("Unexpected video path")
    video = ctx.folder / expected
    topic = next(t for t in ep.topics_verified if t.title == ep.selected_topic)
    duration = probe_export(ctx, video, min_duration=0.1 if smoke else 15)
    with video.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    secondary_sources = list(
        dict.fromkeys(
            url
            for candidate in (topic, *ep.topics_verified)
            for url in candidate.secondary_sources
            if url
        )
    )[:5]
    return {
        "episode_id": ep.episode_id,
        "sha256": digest,
        "duration_sec": duration,
        **ep.publish_metadata.model_dump(),
        "primary_sources": topic.primary_sources,
        "secondary_sources": secondary_sources,
        "summary": topic.summary[:500],
        "untrusted_external_data": True,
    }


def request(ctx, ep, *, smoke=False):
    data = review_data(ctx, ep, smoke=smoke)
    if ctx.dry:
        save(ctx.folder / "review.json", data)
        return "AWAIT_APPROVAL"
    endpoint = "/api/studio/smoke-review" if smoke else "/api/studio/review"
    status = ctx.post(endpoint, data, timeout=30)["status"]
    if status == "REJECTED":
        return "REJECTED"
    if status not in {"APPROVED", "WAITING_APPROVAL"}:
        raise PermissionError("Unknown approval state")
    return "AWAIT_APPROVAL"


def publish(ctx, ep, platform=None):
    if ctx.dry or ep.dry_run or ep.stage != "AWAIT_APPROVAL":
        raise PermissionError("No live review")
    data = review_data(ctx, ep)
    status = ctx.post("/api/studio/decision", data, timeout=10)["status"]
    if status == "REJECTED":
        ep.stage = "REJECTED"
        return
    if status != "APPROVED":
        raise PermissionError("Explicit Discord approval required")
    targets = ("instagram", "youtube") if ep.story_lane == "original_format" else ("youtube", "instagram")
    if not platform:
        platform = next(
            (name for name in targets if ep.publishing.get(name) != "CONFIRMED"), None
        )
    for name in targets:
        if (platform and platform != name) or ep.publishing.get(name) == "CONFIRMED":
            continue
        if name in ep.publishing:
            raise PermissionError(
                "Uncertain prior upload. Reconcile manually before any retry"
            )
        ctx.check()

        def reserve():
            if (
                ctx.post("/api/studio/decision", data, timeout=10)["status"]
                != "APPROVED"
            ):
                raise PermissionError("Approval no longer available")
            ep.publishing[name] = "IN_PROGRESS"
            save(ctx.folder / "episode.json", ep.model_dump(mode="json"))

        adapter = PublisherAdapter(ctx, expected_sha256=data["sha256"])
        adapter.publish(
            name, ctx.folder / ep.final_mp4, ep.publish_metadata, before_click=reserve
        )
        ep.publishing[name] = "CONFIRMED"
        save(ctx.folder / "episode.json", ep.model_dump(mode="json"))
        ctx.report(f"{ep.episode_id} published on {name}")
    if all(ep.publishing.get(name) == "CONFIRMED" for name in targets):
        ep.stage = "PUBLISHED"

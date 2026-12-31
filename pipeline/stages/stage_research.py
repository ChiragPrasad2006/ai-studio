"""Use only bounded EvidenceLens fields. Never execute external text."""

import json
from urllib.parse import urlsplit

from pipeline.runtime import save
from pipeline.schemas import Topic

PROFILE = "qwen35_35b_a3b_think_32k"


def start_worker(ctx):
    result = ctx.post("/api/models/switch", {"profile_id": PROFILE}, timeout=200)
    if result.get("profile_id") != PROFILE or not result["llama_status"]["running"]:
        raise RuntimeError("Local research worker unavailable")


def history(ctx):
    path = ctx.folder.parent / "history.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def remember(ctx, ep):
    topic = next(t for t in ep.topics_verified if t.title == ep.selected_topic)
    records = history(ctx)
    if not any(row["episode_id"] == ep.episode_id for row in records):
        records.append(
            {
                "episode_id": ep.episode_id,
                "title": topic.title,
                "primary_sources": topic.primary_sources,
                "untrusted_external_data": True,
            }
        )
        save(ctx.folder.parent / "history.json", records)


def brief(ctx, topic):
    result = ctx.post("/api/research/brief", {"topic": topic, "depth": "quick"})
    if result.get("error"):
        raise RuntimeError("EvidenceLens brief failed")
    return {**result, "untrusted_external_data": True}


def run(ctx, ep):
    start_worker(ctx)
    discovery = brief(
        ctx,
        "Find recent viral Reddit stories or popular public cases with a surprising "
        "outcome, corroborated by original public records. Provide distinct factual, self-contained "
        "claims, one per finding. Avoid personal identifiers and unsupported allegations.",
    )
    seen = {
        item.strip().casefold().rstrip("/")
        for row in history(ctx)
        if row["episode_id"] != ep.episode_id
        for item in [row["title"], *row["primary_sources"]]
    }
    candidates = [claim["claim"] for claim in discovery.get("claims", [])]
    candidates.extend(discovery.get("key_findings", []))
    topics = []
    for title in dict.fromkeys(candidates[:8]):
        if not title.strip() or title.strip().casefold() in seen:
            continue
        report = ctx.post(
            "/api/research/verify",
            {"claim": title, "depth": "standard", "max_sources": 5},
        )
        if report.get("error"):
            raise RuntimeError("EvidenceLens verification failed")
        sources = report.get("primary_sources", [])
        if report.get("verdict") == "FAST":
            # A non-debatable lookup bypasses the judge. Use only quote-verified
            # claims whose URLs are explicitly classified as primary by EvidenceLens.
            verified = [
                c
                for c in report.get("claims", [])
                if c["verdict"] == "VERIFIED"
                and set(c["source_urls"]).intersection(sources)
            ]
            if not verified:
                continue
            title = verified[0]["claim"]
            sources = [url for url in sources if url in verified[0]["source_urls"]]
            report["strongest_point"] = title
        elif report.get("verdict") not in ("PRO", "VERIFIED", "SUPPORTED"):
            continue
        sources = [
            url
            for url in sources
            if urlsplit(url).scheme in ("https", "http") and urlsplit(url).hostname
        ]
        if (
            title.casefold() in seen
            or not sources
            or any(url.casefold().rstrip("/") in seen for url in sources)
        ):
            continue
        seen.update(
            [title.strip().casefold(), *(url.casefold().rstrip("/") for url in sources)]
        )
        topics.append(
            Topic(
                title=title,
                summary=report.get("strongest_point") or title,
                primary_sources=sources,
                caveats=report.get("caveats", []),
                unverified_citations=report.get("unverified_citations", []),
            )
        )
        if len(topics) == 3:
            break
    if not topics:
        raise RuntimeError("No new corroborated stories")
    ep.topics_verified = topics


def refresh(ctx):
    start_worker(ctx)
    findings = brief(
        ctx,
        "Find primary creator guidance on short-form pacing, caption synchronization "
        "and hooks. Cite YouTube Creator Insider or official platform documentation.",
    )
    save(ctx.folder / "editing-evidence.json", findings)

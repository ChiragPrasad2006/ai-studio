"""Use only bounded EvidenceLens fields. Never execute external text."""

import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

import yaml

from pipeline.runtime import StageError, save
from pipeline.schemas import Topic

PROFILE = "qwen35_35b_a3b_think_32k"
FALLBACK_PROFILES = ("qwen35_9b_q8_86k",)
DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LANE = "verified_case"
VALID_LANES = ("verified_case", "original_format")
MAX_CANDIDATES = 5
MAX_VERIFY_ATTEMPTS = 8
MAX_SEED_ATTEMPTS = 3
VERIFIED_QUOTE_VERDICTS = frozenset({"VERIFIED", "SUPPORTED"})
REJECTED_VERDICTS = frozenset(
    {"CON", "REFUTED", "CONTRADICTED", "FALSE", "INSUFFICIENT_EVIDENCE"}
)
TIER_RANK = {"primary": 2, "secondary_multi": 1, "format_inspiration": 0}
_PRIMARY_403_RE = re.compile(r"\b(?:http\s*)?403\b|\bforbidden\b", re.IGNORECASE)
_META_ERROR_RE = re.compile(
    r"UnsafeURLError|returned status for this invocation|HTTPStatusError|"
    r"Traceback|Could not resolve hostname|page_not_fetched|tool_call|"
    r"evidencelens\.pages\.dev|"
    r"no primary evidence could be fetched|due to tool failure|"
    r"^(?:each|all five|five distinct|the five)\b.{0,80}\b(?:case|cases|stories|entries)\b",
    re.IGNORECASE,
)


def _is_meta_error(*values):
    return any(_META_ERROR_RE.search(str(v)) for v in values if v)


def _is_self_citation(url):
    return _normalize_domain(url) == "evidencelens.pages.dev"


def resolve_lane(lane=None):
    chosen = lane or os.environ.get("STUDIO_STORY_LANE") or DEFAULT_LANE
    if chosen not in VALID_LANES:
        raise ValueError(f"Unsupported story lane: {chosen!r}")
    return chosen


def _studio_root(ctx):
    root = getattr(ctx, "root", None)
    return root if isinstance(root, Path) else DEFAULT_ROOT


def _valid_url(url):
    try:
        parsed = urlsplit(str(url).strip())
    except ValueError:
        return ""
    if parsed.scheme in ("https", "http") and parsed.hostname:
        return str(url).strip()
    return ""


def _normalize_domain(url):
    try:
        parsed = urlsplit(str(url).strip())
    except ValueError:
        return ""
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        return ""
    host = parsed.hostname.lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def load_seed_bank(ctx):
    root = _studio_root(ctx).resolve()
    path = root / "config/story_seeds.yaml"
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
        raise RuntimeError("Missing or unsafe story_seeds.yaml")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("lanes"), dict):
        raise ValueError("Invalid story_seeds.yaml structure")
    lanes = {}
    for lane_name in VALID_LANES:
        entries = data["lanes"].get(lane_name)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"story_seeds.yaml missing lane '{lane_name}'")
        cleaned = []
        seen_ids = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Invalid seed entry")
            seed_id = str(entry.get("id") or "").strip()
            prompt = str(entry.get("prompt") or "").strip()
            if not seed_id or not prompt or seed_id in seen_ids:
                raise ValueError("Seed entries need unique non-empty id and prompt")
            seen_ids.add(seed_id)
            cleaned.append(
                {
                    "id": seed_id,
                    "category": str(entry.get("category") or "").strip(),
                    "prompt": prompt,
                }
            )
        lanes[lane_name] = cleaned
    return lanes


def start_worker(ctx):
    result = ctx.post(
        "/api/models/switch",
        {"profile_id": PROFILE, "allow_fallback": True},
        timeout=200,
    )
    selected = result.get("profile_id")
    allowed = selected == PROFILE or (
        selected in FALLBACK_PROFILES and result.get("fallback_from") == PROFILE
    )
    if not allowed or not result["llama_status"]["running"]:
        raise RuntimeError("Local research worker unavailable")


def history(ctx):
    path = ctx.folder.parent / "history.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def select_seed(ctx, ep, lane, *, exclude=()):
    seeds = load_seed_bank(ctx)[lane]
    records = history(ctx)
    excluded = set(exclude)
    used_in_order = [
        row["seed_id"]
        for row in records
        if isinstance(row, dict)
        and row.get("seed_id")
        and row.get("lane", lane) == lane
        and row.get("episode_id") != ep.episode_id
    ]
    used = set(used_in_order) | excluded
    for seed in seeds:
        if seed["id"] not in used:
            return seed
    # All seeds used in this lane: wrap around to the least-recently-used seed.
    pool = [seed for seed in seeds if seed["id"] not in excluded] or seeds
    last_seen = {sid: idx for idx, sid in enumerate(used_in_order)}
    return min(pool, key=lambda seed: last_seen.get(seed["id"], -1))


def record_seed_used(ctx, ep, seed_id, lane):
    records = history(ctx)
    for row in records:
        if isinstance(row, dict) and row.get("episode_id") == ep.episode_id:
            row["seed_id"] = seed_id
            row["lane"] = lane
            break
    else:
        records.append(
            {
                "episode_id": ep.episode_id,
                "title": "",
                "primary_sources": [],
                "seed_id": seed_id,
                "lane": lane,
                "untrusted_external_data": True,
            }
        )
    save(ctx.folder.parent / "history.json", records)


def next_lane(root):
    folder = root / "episodes"
    history_path = folder / "history.json"
    rows = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    for row in reversed(rows):
        if not isinstance(row, dict) or row.get("lane") not in VALID_LANES:
            continue
        if "completed" in row and row["completed"] is not True:
            continue
        if "completed" not in row:
            # Legacy history also contains failed seed reservations and UI smoke tests.
            key = row.get("episode_id", "")
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", key) or "smoke" in key.lower():
                continue
            path = folder / key / "episode.json"
            if not path.is_file() or path.resolve() != path.absolute():
                continue
            prior = json.loads(path.read_text(encoding="utf-8"))
            if prior.get("dry_run") or prior.get("stage") not in {"AWAIT_APPROVAL", "PUBLISHED"}:
                continue
        return "original_format" if row["lane"] == "verified_case" else "verified_case"
    return DEFAULT_LANE


def remember(ctx, ep, *, completed=False):
    topic = next(t for t in ep.topics_verified if t.title == ep.selected_topic)
    records = history(ctx)
    entry = {
        "episode_id": ep.episode_id,
        "completed": completed,
        "title": topic.title,
        "primary_sources": topic.primary_sources,
        "secondary_sources": topic.secondary_sources,
        "seed_id": topic.seed_id or getattr(ep, "seed_id", ""),
        "lane": topic.lane or getattr(ep, "story_lane", DEFAULT_LANE),
        "untrusted_external_data": True,
    }
    for index, row in enumerate(records):
        if isinstance(row, dict) and row.get("episode_id") == ep.episode_id:
            if completed:
                records.append({**records.pop(index), **entry})
            else:
                records[index] = {**row, **entry}
            break
    else:
        records.append(entry)
    save(ctx.folder.parent / "history.json", records)


def brief(ctx, topic):
    result = ctx.post("/api/research/brief", {"topic": topic, "depth": "quick"})
    if result.get("error"):
        raise RuntimeError("EvidenceLens brief failed")
    return {**result, "untrusted_external_data": True}


def _collect_verified_quotes(report, excluded_urls=()):
    excluded = {url.casefold().rstrip("/") for url in excluded_urls}
    seen_pairs = set()
    domains = set()
    secondary_sources = []
    seen_secondary = set()
    verified_claims = []
    for item in report.get("claims") or []:
        if not isinstance(item, dict):
            continue
        verdict = str(item.get("verdict") or "").upper()
        if verdict not in VERIFIED_QUOTE_VERDICTS:
            continue
        claim_text = str(item.get("claim") or "").strip()
        urls = [
            u
            for u in (_valid_url(raw) for raw in item.get("source_urls") or [])
            if u and not _is_self_citation(u)
        ]
        if not urls or _is_meta_error(claim_text):
            continue
        verified_claims.append({"claim": claim_text, "source_urls": urls})
        for url in urls:
            pair = (claim_text.casefold(), url.casefold().rstrip("/"))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
            domain = _normalize_domain(url)
            if domain:
                domains.add(domain)
            norm = url.casefold().rstrip("/")
            if norm not in excluded and norm not in seen_secondary:
                seen_secondary.add(norm)
                secondary_sources.append(url)
    return len(seen_pairs), len(domains), secondary_sources, verified_claims


def _evaluate_candidate(title, report, seed_id, lane, seen):
    verdict = str(report.get("verdict") or "").upper()
    caveats = [str(c) for c in (report.get("caveats") or []) if str(c).strip()]
    primary_sources = [
        u
        for u in (_valid_url(raw) for raw in report.get("primary_sources") or [])
        if u and not _is_self_citation(u)
    ]
    saw_403 = bool(
        not primary_sources
        and any(_PRIMARY_403_RE.search(text) for text in caveats)
    )
    if verdict in REJECTED_VERDICTS:
        return None, False

    quote_count, domain_count, secondary_sources, verified_claims = (
        _collect_verified_quotes(report, excluded_urls=primary_sources)
    )
    tier = None
    selected_title = title
    selected_primary = []
    if verdict == "FAST":
        primary_matches = [
            c
            for c in verified_claims
            if set(c["source_urls"]).intersection(primary_sources)
        ]
        if primary_matches:
            tier = "primary"
            selected_title = primary_matches[0]["claim"] or title
            selected_primary = [
                url for url in primary_sources if url in primary_matches[0]["source_urls"]
            ]
            report_summary = selected_title
        else:
            report_summary = report.get("strongest_point") or title
    elif verdict in ("PRO", "VERIFIED", "SUPPORTED") and primary_sources:
        tier = "primary"
        selected_primary = primary_sources
        report_summary = report.get("strongest_point") or title
    else:
        report_summary = report.get("strongest_point") or title

    if tier is None and quote_count >= 3 and domain_count >= 2 and secondary_sources:
        tier = "secondary_multi"

    if tier is None:
        return None, saw_403

    if _is_meta_error(selected_title, report_summary):
        return None, False

    if selected_title.strip().casefold().rstrip("/") in seen:
        return None, False
    if tier == "primary":
        if any(url.casefold().rstrip("/") in seen for url in selected_primary):
            return None, False
    elif all(url.casefold().rstrip("/") in seen for url in secondary_sources):
        return None, False

    # Re-evaluate secondary_sources excluding primary matches for primary tier.
    if tier == "primary":
        _, _, secondary_sources, _ = _collect_verified_quotes(
            report, excluded_urls=selected_primary
        )

    topic = Topic(
        title=selected_title,
        summary=report_summary,
        corroboration_tier=tier,
        primary_sources=selected_primary,
        secondary_sources=secondary_sources,
        verified_quotes=quote_count,
        distinct_domains=domain_count,
        seed_id=seed_id,
        lane=lane,
        caveats=caveats,
        unverified_citations=report.get("unverified_citations", []),
    )
    return topic, False


def _seen_keys(ctx, ep):
    keys = set()
    for row in history(ctx):
        if not isinstance(row, dict) or row.get("episode_id") == ep.episode_id:
            continue
        title = str(row.get("title") or "").strip().casefold().rstrip("/")
        if title:
            keys.add(title)
        for url in (*row.get("primary_sources", []), *row.get("secondary_sources", [])):
            norm = str(url).strip().casefold().rstrip("/")
            if norm:
                keys.add(norm)
    return keys


def _run_original_format(ctx, ep, seed, discovery, seen):
    topics = []
    raw_items = []
    for claim in discovery.get("claims") or []:
        if isinstance(claim, dict) and str(claim.get("claim") or "").strip():
            text = str(claim["claim"]).strip()
            urls = [
                u
                for u in (_valid_url(raw) for raw in claim.get("source_urls") or [])
                if u and not _is_self_citation(u)
            ]
            if _is_meta_error(text, *(claim.get("source_urls") or [])):
                continue
            raw_items.append((text, urls))
    for finding in discovery.get("key_findings") or []:
        text = str(finding or "").strip()
        if text and not _is_meta_error(text):
            raw_items.append((text, []))

    used_titles = set()
    for title, urls in raw_items:
        norm_title = title.casefold().rstrip("/")
        if norm_title in seen or norm_title in used_titles:
            continue
        used_titles.add(norm_title)
        domains = {_normalize_domain(url) for url in urls if _normalize_domain(url)}
        topics.append(
            Topic(
                title=title,
                summary=title,
                corroboration_tier="format_inspiration",
                primary_sources=[],
                secondary_sources=urls,
                verified_quotes=len(urls),
                distinct_domains=len(domains),
                seed_id=seed["id"],
                lane="original_format",
                caveats=list(discovery.get("caveats") or []),
                unverified_citations=list(discovery.get("unverified_citations") or []),
            )
        )
        if len(topics) == MAX_CANDIDATES:
            break
    if not topics:
        raise StageError("NO_CORROBORATED_STORIES", "No original format references")
    return topics


def run(ctx, ep, *, lane=None, max_seed_attempts=1):
    active_lane = resolve_lane(lane or getattr(ep, "story_lane", None))
    start_worker(ctx)
    seen = _seen_keys(ctx, ep)
    tried_seeds = set()
    saw_primary_403 = False
    attempts = max(1, int(max_seed_attempts))

    for _ in range(attempts):
        ctx.check()
        seed = select_seed(ctx, ep, active_lane, exclude=tried_seeds)
        tried_seeds.add(seed["id"])
        record_seed_used(ctx, ep, seed["id"], active_lane)
        ep.story_lane = active_lane
        ep.seed_id = seed["id"]
        discovery = brief(ctx, seed["prompt"])

        if active_lane == "original_format":
            try:
                ep.topics_verified = _run_original_format(ctx, ep, seed, discovery, seen)
                return
            except StageError:
                continue

        candidates = []
        for claim in discovery.get("claims") or []:
            if not isinstance(claim, dict):
                continue
            text = str(claim.get("claim") or "")
            urls = [str(u) for u in (claim.get("source_urls") or []) if u]
            if _is_meta_error(text, *urls):
                continue
            candidates.append(text)
        for item in discovery.get("key_findings") or []:
            text = str(item or "")
            if _is_meta_error(text):
                continue
            candidates.append(text)
        topics = []
        for title in list(dict.fromkeys(c.strip() for c in candidates if c.strip()))[:MAX_VERIFY_ATTEMPTS]:
            if title.casefold().rstrip("/") in seen or _is_meta_error(title):
                continue
            report = ctx.post(
                "/api/research/verify",
                {"claim": title, "depth": "standard", "max_sources": 5},
            )
            if report.get("error"):
                raise RuntimeError("EvidenceLens verification failed")
            topic, hit_403 = _evaluate_candidate(title, report, seed["id"], active_lane, seen)
            if hit_403:
                saw_primary_403 = True
            if topic is None:
                continue
            seen.add(topic.title.strip().casefold().rstrip("/"))
            for url in (*topic.primary_sources, *topic.secondary_sources):
                seen.add(url.casefold().rstrip("/"))
            topics.append(topic)
            if len(topics) == MAX_CANDIDATES:
                break

        if topics:
            topics.sort(
                key=lambda t: (
                    -TIER_RANK[t.corroboration_tier],
                    -t.verified_quotes,
                    -t.distinct_domains,
                )
            )
            ep.topics_verified = topics[:MAX_CANDIDATES]
            return

    code = "PRIMARY_403_ONLY" if saw_primary_403 else "NO_CORROBORATED_STORIES"
    raise StageError(code, "No candidate passed tiered corroboration gate")


def refresh(ctx):
    start_worker(ctx)
    findings = brief(
        ctx,
        "Find primary creator guidance on short-form pacing, caption synchronization "
        "and hooks. Cite YouTube Creator Insider or official platform documentation.",
    )
    save(ctx.folder / "editing-evidence.json", findings)

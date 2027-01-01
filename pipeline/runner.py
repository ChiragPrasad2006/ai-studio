"""Nightly stage driver. Entry points never publish as a continuation of production."""

import argparse
from datetime import timedelta
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

from pydantic import TypeAdapter

from scripts.episode_gate import gate
from . import cleanup, dry_run
from .checkpoints import ORDER, fingerprint, first_incomplete
from .deadline import Cutoff, Deadline, now
from .runtime import Runtime, StageError, save, win_job
from .schemas import Episode, EpisodeId
from .stages import (
    stage_audio_video,
    stage_codex_resolve,
    stage_gemini_assets,
    stage_gemini_script,
    stage_research,
    stage_review_publish,
)

ROOT = Path(__file__).resolve().parents[1]


class ManualLimit:
    def __init__(self):
        start = now()
        self.target = start + timedelta(minutes=30)
        if 2 <= start.hour < 7:
            self.target = min(
                self.target, start.replace(hour=7, minute=0, second=0, microsecond=0)
            )

    def remaining(self):
        seconds = (self.target - now()).total_seconds()
        if seconds <= 0:
            raise Cutoff("Manual session expired")
        return seconds


def persist(ctx, ep):
    data = ep.model_dump(mode="json")
    Episode.model_validate_json(json.dumps(data))
    save(ctx.folder / "episode.json", data)


def execute(ctx, ep, stage, *, smoke=False):
    if ctx.dry:
        dry_run.produce(ctx, ep, stage)
        return
    if stage == "RESEARCH_DONE":
        if ep.series_slug and ep.part_idx > 1:
            from .series import continue_case
            continue_case(ctx.root, ep)
            return
        stage_research.run(
            ctx,
            ep,
            lane=ep.story_lane,
            max_seed_attempts=stage_research.MAX_SEED_ATTEMPTS,
        )
    elif stage == "SCRIPT_DONE":
        stage_gemini_script.run(ctx, ep)
    elif stage == "ASSETS_DONE":
        if not ctx.llm_requested:
            stage_gemini_script.ui_model(ctx)
        # Never reuse images taken from a different script or conversation.
        assets = ctx.folder / "assets"
        if assets.exists() and (
            "ASSETS_DONE" in ep.stage_timings
            or not (assets / "marker").is_file()
            or (assets / "marker").read_text() != ep.gemini_marker
        ):
            assets.rename(ctx.folder / f"superseded-assets-{time.time_ns()}")
        assets.mkdir(exist_ok=True)
        (assets / "marker").write_text(ep.gemini_marker)
        try:
            stage_gemini_assets.run(ctx, ep)
        except Cutoff:
            stage_gemini_script.close_gemini()
            raise
        stage_gemini_script.close_gemini()
    elif stage in ("AUDIO_DONE", "VIDEO_DONE", "EDIT_DONE"):
        total_sec = sum(s.duration_sec for s in ep.scenes)
        if stage in {"VIDEO_DONE", "EDIT_DONE"} and not smoke and not 15 <= total_sec <= 60:
            raise StageError(
                "DURATION_OUT_OF_RANGE",
                "Narration outside the 15–60 second delivery window",
            )
        if ctx.gpu.lease is None:
            ctx.gpu.release_llm()
        ctx.gpu.wait_free()
        if stage == "AUDIO_DONE":
            stage_audio_video.audio(ctx, ep)
        elif stage == "VIDEO_DONE":
            if ep.story_lane == "original_format":
                from .stages import stage_omni_video

                stage_omni_video.video(ctx, ep)
            else:
                stage_audio_video.video(ctx, ep)
        else:
            stage_codex_resolve.run(ctx, ep, smoke=smoke)


def drive(ctx, ep, *, stop_after=None, publish=False, platform=None, smoke=False,
          skip_asset_cleanup=False, assets_cleaned=False):
    current = "INIT"
    if ep.dry_run != ctx.dry or ep.episode_id != ctx.folder.name:
        ctx.close()
        raise PermissionError("Episode identity or run mode mismatch")
    try:
        if assets_cleaned and ep.stage != "AWAIT_ASSET_CLEANUP":
            raise PermissionError("Episode is not awaiting asset cleanup")
        if ep.stage in ("PUBLISHED", "REJECTED"):
            if publish:
                raise PermissionError("Episode already closed")
            return ep
        if not publish and ep.stage != "AWAIT_APPROVAL":
            ep.deadline_ist = ctx.deadline.target
        ctx.check()
        if ep.stage == "AWAIT_ASSET_CLEANUP":
            current = ep.stage
            if publish:
                raise PermissionError("Asset cleanup pending")
            if assets_cleaned:
                cleanup.reseal(ctx, ep)
                persist(ctx, ep)
            elif not skip_asset_cleanup:
                cleanup.notify(ctx, ep)
                return ep
        index = first_incomplete(ctx, ep)
        if publish or ep.stage == "AWAIT_APPROVAL":
            if index != len(ORDER):
                raise PermissionError("Reviewed episode artifacts have changed")
            if publish:
                current = "PUBLISH"
                stage_review_publish.publish(ctx, ep, platform)
            elif not ctx.dry:
                data = stage_review_publish.review_data(ctx, ep)
                if ctx.post("/api/studio/decision", data)["status"] == "REJECTED":
                    ep.stage = "REJECTED"
            persist(ctx, ep)
            return ep
        for stale in ORDER[index:]:
            ep.checkpoints.pop(stale, None)
        if stop_after in ORDER and index > ORDER.index(stop_after):
            return ep
        if not ctx.dry and index >= 2:
            stage_research.remember(ctx, ep)
        for current in ORDER[index:]:
            ctx.check()
            start = time.monotonic()
            execute(ctx, ep, current, smoke=smoke)
            ctx.check()
            ep.checkpoints[current] = fingerprint(ctx, ep, current, write=True)
            ep.stage_timings[current] = time.monotonic() - start
            ep.stage = current
            ep.reason_code = ""
            if current == "ASSETS_DONE" and not (ctx.dry or skip_asset_cleanup):
                ep.stage = "AWAIT_ASSET_CLEANUP"
                persist(ctx, ep)
                # Runtime.close unloads the UI model. Do not delay the operator
                # notice while waiting for media-engine VRAM that isn't needed yet.
                cleanup.notify(ctx, ep)
                return ep
            if current == "ASSETS_DONE" and not ctx.dry:
                ctx.gpu.release_llm()
            persist(ctx, ep)
            if current == "SCRIPT_DONE" and not ctx.dry:
                stage_research.remember(ctx, ep)
                if ep.series_slug:
                    from .series import track
                    track(ctx.root, ep)
            if stop_after == current:
                return ep
        current = "AWAIT_APPROVAL"
        ctx.check()
        start = time.monotonic()
        ep.stage = stage_review_publish.request(ctx, ep, smoke=smoke)
        ep.stage_timings[current] = time.monotonic() - start
        ep.reason_code = ""
        persist(ctx, ep)
        if not ctx.dry and not smoke and ep.stage == "AWAIT_APPROVAL":
            stage_research.remember(ctx, ep, completed=True)
            if ep.series_slug:
                from .series import track
                track(ctx.root, ep)
        return ep
    except StageError as exc:
        exc.stage = current
        if not publish and ep.stage not in ("AWAIT_ASSET_CLEANUP", "AWAIT_APPROVAL", "REJECTED", "PUBLISHED"):
            ep.stage = "FAILED"
        ep.reason_code = exc.code
        message = f"{current}: {exc.code}"
        ep.errors.append(message)
        persist(ctx, ep)
        ctx.report(
            f"{ep.episode_id} {ep.stage} at {message}. Check the local episode before resuming."
        )
        raise
    except Exception as exc:
        # Never persist raw desktop text, provider responses or command lines.
        cutoff = (
            isinstance(exc, Cutoff)
            or ctx.deadline.target <= getattr(ctx.deadline, "current", now)()
        )
        if not publish and ep.stage not in ("AWAIT_ASSET_CLEANUP", "AWAIT_APPROVAL", "REJECTED", "PUBLISHED"):
            ep.stage = "PAUSED_DEADLINE" if cutoff else "FAILED"
        message = f"{current}: {type(exc).__name__}"
        if isinstance(exc, stage_gemini_script.UIError):
            message += " (inspect the allowlisted window and its selectors)"
        elif isinstance(exc, PermissionError):
            message += " (check approval and prior upload receipts)"
        ep.errors.append(message)
        persist(ctx, ep)
        ctx.report(
            f"{ep.episode_id} {ep.stage} at {message}. Check the local episode before resuming."
        )
        if not cutoff or publish:
            raise
        return ep
    finally:
        ctx.close()


def _no_issues_reason(root):
    import shutil

    if shutil.disk_usage(root).free < 10 * 1024**3:
        return "free disk below 10 GiB"
    today = now().date().isoformat()
    for p in sorted((root / "episodes").glob("*/episode.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("dry_run"):
            continue
        stage = data.get("stage")
        if stage in {"AWAIT_APPROVAL", "AWAIT_ASSET_CLEANUP"}:
            return f"pending {stage} episode ({data.get('episode_id', p.parent.name)})"
        if stage == "PUBLISHED" and str(data.get("created_at_ist", ""))[:10] == today:
            return f"episode already published today ({data.get('episode_id', p.parent.name)})"
    if (root / "episodes" / f"short-{today}" / "episode.json").exists():
        return f"today's episode already exists (short-{today})"
    return "nightly gate returned no eligible episode"


def main(argv=None, root=ROOT):
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-nightly", action="store_true")
    mode.add_argument("--manual", action="store_true")
    mode.add_argument("--publish", metavar="EPISODE")
    mode.add_argument("--stitch-series", metavar="SLUG")
    mode.add_argument("--refresh-editing-skill", action="store_true")
    parser.add_argument("--resume")
    edits = parser.add_mutually_exclusive_group()
    edits.add_argument("--assets-cleaned", action="store_true")
    edits.add_argument("--skip-asset-cleanup", action="store_true")
    parser.add_argument("--series-slug")
    parser.add_argument("--part-idx", type=int)
    parser.add_argument("--total-parts", type=int)
    parser.add_argument("--platform", choices=["youtube", "instagram"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--deadline-ist")
    parser.add_argument("--lane", choices=list(stage_research.VALID_LANES))
    parser.add_argument("--stop-after", choices=[*ORDER, "AWAIT_APPROVAL"])
    args = parser.parse_args(argv)
    if args.assets_cleaned and (not args.resume or args.dry_run or args.publish or args.run_nightly):
        parser.error("--assets-cleaned requires a live manual resume")
    if args.series_slug or args.part_idx is not None or args.total_parts is not None:
        if not args.series_slug or args.resume or args.publish or args.stitch_series or args.smoke or args.refresh_editing_skill:
            parser.error("Specify series metadata only for a new verified case")
    if args.platform and not args.publish:
        parser.error("--platform requires --publish")
    if args.publish or args.refresh_editing_skill or args.stitch_series:
        if args.dry_run or args.resume or args.stop_after or args.skip_asset_cleanup or args.lane or args.smoke:
            parser.error("Manual actions cannot be combined with production options")
    elif not (args.run_nightly or args.manual or args.resume or args.dry_run):
        parser.error("Choose an action")
    with win_job().gpu_lease("studio-pipeline"):
        if args.stitch_series:
            from .series import stitch
            print(stitch(root, args.stitch_series, ManualLimit()))
            return 0
        if args.refresh_editing_skill:
            ctx = Runtime(root, root / ".cache", ManualLimit())
            try:
                stage_research.refresh(ctx)
            finally:
                ctx.close()
            print("Review .cache/editing-evidence.json before editing the playbook")
            return 0
        episode_id = args.publish or args.resume
        result = None
        if args.manual and not args.dry_run:
            if not episode_id:
                episode_id = f"ep-{now().date().isoformat()}-{uuid4().hex[:6]}"
        elif not args.dry_run and not args.publish:
            result = gate(root)
            if result == "NO_ISSUES" and not args.resume:
                print(result)
                print(f"NO_ISSUES: {_no_issues_reason(root)}", file=sys.stderr)
                return 0
            if not episode_id:
                episode_id = json.loads(result)["episode_id"]
        if not episode_id:
            episode_id = "dry-" + uuid4().hex[:12]
        TypeAdapter(EpisodeId).validate_python(episode_id)
        folder = root / "episodes" / episode_id
        if folder.resolve() != folder.absolute() or folder.is_reserved():
            raise PermissionError("Unsafe episode root")
        path = folder / "episode.json"
        if args.dry_run or args.publish:
            deadline = ManualLimit()
        elif (args.manual or args.assets_cleaned) and not args.deadline_ist:
            deadline = Deadline(nightly=False)
            deadline.target = min(
                now() + timedelta(hours=5),
                deadline.target if deadline.target > now() else deadline.target + timedelta(days=1),
            )
        else:
            deadline = Deadline(args.deadline_ist or "07:00", nightly=not args.manual)
        if path.is_file():
            ep = Episode.model_validate_json(path.read_bytes())
            if args.lane and args.lane != ep.story_lane:
                if ep.checkpoints or ep.series_slug:
                    raise PermissionError("Cannot change lanes after research")
                ep.story_lane = args.lane
            if ep.stage == "AWAIT_APPROVAL" and not args.run_nightly:
                deadline = ManualLimit()
        else:
            if args.publish or args.assets_cleaned or (args.resume and not (args.run_nightly or args.manual)):
                raise FileNotFoundError("Unknown episode")
            active_lane = args.lane or ("verified_case" if args.series_slug else stage_research.next_lane(root))
            ep = Episode(
                episode_id=episode_id,
                created_at_ist=now(),
                deadline_ist=deadline.target,
                dry_run=args.dry_run,
                story_lane=active_lane,
                series_slug=args.series_slug,
                part_idx=1 if args.part_idx is None else args.part_idx,
                total_parts=1 if args.total_parts is None else args.total_parts,
            )
        if (
            not args.dry_run
            and not args.publish
            and not args.manual
            and not args.assets_cleaned
            and ep.stage not in {"AWAIT_APPROVAL", "PUBLISHED", "REJECTED"}
        ):
            if result == "NO_ISSUES" or json.loads(result)["episode_id"] != episode_id:
                raise PermissionError("Nightly gate declined this episode")
        folder.mkdir(parents=True, exist_ok=True)
        for sub in ("assets", "audio", "clips", "exports"):
            if (folder / sub).resolve() != folder / sub:
                raise PermissionError("Unsafe episode subdirectory")
        ctx = Runtime(root, folder, deadline, args.dry_run)
        if not path.exists():
            persist(ctx, ep)
        drive(
            ctx,
            ep,
            stop_after=args.stop_after,
            publish=bool(args.publish),
            platform=args.platform,
            smoke=args.smoke,
            skip_asset_cleanup=args.skip_asset_cleanup,
            assets_cleaned=args.assets_cleaned,
        )
        print(f"{ep.episode_id} {ep.stage} {path}")
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except StageError as exc:
        label = f"{exc.stage}: {exc.code}" if exc.stage else exc.code
        print(
            f"Studio stopped ({label}). Inspect local prerequisites and episode.json.",
            file=sys.stderr,
        )
        sys.exit(1)
    except (Exception, KeyboardInterrupt) as exc:
        print(
            f"Studio stopped ({type(exc).__name__}). Inspect local prerequisites and episode.json.",
            file=sys.stderr,
        )
        sys.exit(1)

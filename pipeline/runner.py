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
from . import dry_run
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
        stage_research.run(ctx, ep, lane=ep.story_lane)
    elif stage == "SCRIPT_DONE":
        stage_gemini_script.run(ctx, ep)
    elif stage == "ASSETS_DONE":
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
        ctx.gpu.release_llm()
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
            stage_audio_video.video(ctx, ep)
        else:
            stage_codex_resolve.run(ctx, ep, smoke=smoke)


def drive(ctx, ep, *, stop_after=None, publish=False, platform=None, smoke=False):
    current = "INIT"
    if ep.dry_run != ctx.dry or ep.episode_id != ctx.folder.name:
        ctx.close()
        raise PermissionError("Episode identity or run mode mismatch")
    try:
        if ep.stage in ("PUBLISHED", "REJECTED"):
            if publish:
                raise PermissionError("Episode already closed")
            return ep
        if not publish and ep.stage != "AWAIT_APPROVAL":
            ep.deadline_ist = ctx.deadline.target
        ctx.check()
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
            persist(ctx, ep)
            if current == "SCRIPT_DONE" and not ctx.dry:
                stage_research.remember(ctx, ep)
            if stop_after == current:
                return ep
        current = "AWAIT_APPROVAL"
        ctx.check()
        start = time.monotonic()
        ep.stage = stage_review_publish.request(ctx, ep, smoke=smoke)
        ep.stage_timings[current] = time.monotonic() - start
        ep.reason_code = ""
        persist(ctx, ep)
        return ep
    except StageError as exc:
        exc.stage = current
        if not publish and ep.stage not in ("AWAIT_APPROVAL", "REJECTED", "PUBLISHED"):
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
        if not publish and ep.stage not in ("AWAIT_APPROVAL", "REJECTED", "PUBLISHED"):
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


def main(argv=None, root=ROOT):
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-nightly", action="store_true")
    mode.add_argument("--publish", metavar="EPISODE")
    mode.add_argument("--refresh-editing-skill", action="store_true")
    parser.add_argument("--resume")
    parser.add_argument("--platform", choices=["youtube", "instagram"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--deadline-ist", default="07:00")
    parser.add_argument("--lane", choices=list(stage_research.VALID_LANES))
    parser.add_argument("--stop-after", choices=[*ORDER, "AWAIT_APPROVAL"])
    args = parser.parse_args(argv)
    active_lane = stage_research.resolve_lane(args.lane)
    if args.platform and not args.publish:
        parser.error("--platform requires --publish")
    if args.publish or args.refresh_editing_skill:
        if args.dry_run or args.resume or args.stop_after:
            parser.error("Manual actions cannot be combined with production options")
    elif not (args.run_nightly or args.resume or args.dry_run):
        parser.error("Choose an action")
    with win_job().gpu_lease("studio-pipeline"):
        if args.refresh_editing_skill:
            ctx = Runtime(root, root / ".cache", ManualLimit())
            try:
                stage_research.refresh(ctx)
            finally:
                ctx.close()
            print("Review .cache/editing-evidence.json before editing the playbook")
            return 0
        episode_id = args.publish or args.resume
        if not args.dry_run and not args.publish:
            result = gate(root)
            if result == "NO_ISSUES" and not args.resume:
                print(result)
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
        else:
            deadline = Deadline(args.deadline_ist)
        if path.is_file():
            ep = Episode.model_validate_json(path.read_bytes())
            if args.lane and ep.stage not in ("AWAIT_APPROVAL", "PUBLISHED", "REJECTED"):
                ep.story_lane = active_lane
            if ep.stage == "AWAIT_APPROVAL" and not args.run_nightly:
                deadline = ManualLimit()
        else:
            if args.publish or (args.resume and not args.run_nightly):
                raise FileNotFoundError("Unknown episode")
            ep = Episode(
                episode_id=episode_id,
                created_at_ist=now(),
                deadline_ist=deadline.target,
                dry_run=args.dry_run,
                story_lane=active_lane,
            )
        if (
            not args.dry_run
            and not args.publish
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

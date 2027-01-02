"""Stage 5 Creative Director editor powered strictly by Kdenlive / PhotoCraft / Blender MCP."""

import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import time
import tomllib

import numpy as np
from pydantic import BaseModel, Field

from pipeline.assembly import (
    ALLOWED_TRANSITIONS, FFMPEG, OMNI_DELOGO_FILTER, PictureSegment, SHORT_FPS, VIDEO_CODEC,
    frame_counts, mix_audio, normalize_transition, omni_delogo_for, prepare_picture,
    preprocess_clean_clip, probe_video_info, rain_cue, sanitize_trim_segments, short_beats,
    trim_narration_and_map, write_kinetic_ass, write_playlist,
)
from pipeline.assembly import FILL_CROP_FILTER as FILL_CROP_FILTER
from pipeline.deadline import Cutoff
from pipeline.runtime import CommandFailed, save
from .agy_editor import KDENLIVE_TOOLS, PHOTOCRAFT_TOOLS, is_quota_failure, run_helium
from .blender_composite import composite

CODEX_WEB_SEARCH_MODE = "live"
ALLOWED_MOVEMENTS = {"", "push", "punch"}


class DirectorBeat(BaseModel):
    at_sec: float = Field(ge=0.0, le=60.0)
    kind: str = Field(min_length=1, max_length=60)
    note: str = Field(default="", max_length=600)


class DirectorAudioCue(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    kind: str = Field(pattern="^(bed|spot)$")
    start_sec: float = Field(ge=0.0, le=60.0)
    gain_db: float = Field(ge=-28.0, le=-5.0)
    reason: str = Field(default="", max_length=600)


class DirectorScenePlan(BaseModel):
    idx: int = Field(ge=1)
    source_start: float = Field(default=0.0, ge=0.0, le=30.0)
    trim_windows: list[list[float]] = Field(default_factory=list)
    speed: float = Field(default=1.0, ge=0.75, le=1.5)
    transition: str = Field(default="fade")
    hard_cut: bool = False
    movement: str = Field(default="")
    punch_zoom: float = Field(default=1.04, ge=1.0, le=1.16)
    shake_at: float | None = Field(default=None, ge=0.0, le=20.0)
    pulse_at: float | None = Field(default=None, ge=0.0, le=20.0)
    defect_note: str = Field(default="", max_length=1200)


class DirectorPlan(BaseModel):
    version: int = 1
    source: str = Field(default="codex_astra", max_length=600)
    watermark_strategy: str = Field(min_length=1, max_length=600)
    target_duration_sec: float = Field(ge=15.0, le=60.0)
    hook_note: str = Field(default="", max_length=1200)
    scenes: list[DirectorScenePlan] = Field(min_length=1)
    beats: list[DirectorBeat] = Field(default_factory=list)
    audio_cues: list[DirectorAudioCue] = Field(default_factory=list)


def director_json_schema() -> dict:
    """Return a strict JSON Schema accepted by `codex exec --output-schema`."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "version", "source", "watermark_strategy", "target_duration_sec",
            "hook_note", "scenes", "beats", "audio_cues",
        ],
        "properties": {
            "version": {"type": "integer"},
            "source": {"type": "string"},
            "watermark_strategy": {"type": "string"},
            "target_duration_sec": {"type": "number"},
            "hook_note": {"type": "string"},
            "scenes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "idx", "source_start", "trim_windows", "speed",
                        "transition", "hard_cut", "movement", "punch_zoom",
                        "shake_at", "pulse_at", "defect_note",
                    ],
                    "properties": {
                        "idx": {"type": "integer"},
                        "source_start": {"type": "number"},
                        "trim_windows": {
                            "type": "array",
                            "items": {
                                "type": "array",
                                "items": {"type": "number"},
                            },
                        },
                        "speed": {"type": "number"},
                        "transition": {"type": "string", "enum": sorted(ALLOWED_TRANSITIONS)},
                        "hard_cut": {"type": "boolean"},
                        "movement": {"type": "string", "enum": sorted(ALLOWED_MOVEMENTS)},
                        "punch_zoom": {"type": "number"},
                        "shake_at": {"type": ["number", "null"]},
                        "pulse_at": {"type": ["number", "null"]},
                        "defect_note": {"type": "string"},
                    },
                },
            },
            "beats": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["at_sec", "kind", "note"],
                    "properties": {
                        "at_sec": {"type": "number"},
                        "kind": {"type": "string"},
                        "note": {"type": "string"},
                    },
                },
            },
            "audio_cues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name", "kind", "start_sec", "gain_db", "reason"],
                    "properties": {
                        "name": {"type": "string"},
                        "kind": {"type": "string", "enum": ["bed", "spot"]},
                        "start_sec": {"type": "number"},
                        "gain_db": {"type": "number"},
                        "reason": {"type": "string"},
                    },
                },
            },
        },
    }


def sanitize_director_plan(plan: DirectorPlan, *, clip_durations: dict[int, float] | None = None) -> DirectorPlan:
    """Ban 'dissolve', clamp speeds/zooms, and expand trims to eliminate <1.0s orphan slivers."""
    cleaned_scenes = []
    for s in plan.scenes:
        dur = (clip_durations or {}).get(s.idx, 10.0)
        expanded, _kept = sanitize_trim_segments(
            dur, s.trim_windows, source_start=s.source_start, min_segment_sec=1.0,
        )
        cleaned_scenes.append(s.model_copy(update={
            "trim_windows": [list(t) for t in expanded],
            "transition": normalize_transition(s.transition),
            "movement": s.movement if s.movement in ALLOWED_MOVEMENTS else "",
            "speed": round(max(0.75, min(1.5, s.speed)), 3),
            "punch_zoom": round(max(1.0, min(1.16, s.punch_zoom)), 3),
        }))
    return plan.model_copy(update={"scenes": cleaned_scenes})


def build_fallback_director_plan(ep, audio_plan, cues, clip_sizes) -> DirectorPlan:
    """Deterministic NLE Director plan used only when Codex vision planning errors."""
    has_omni = any((w, h) == (720, 1280) for w, h in clip_sizes)
    watermark_strategy = (
        f"Apply {OMNI_DELOGO_FILTER} on 720x1280 Omni clips before {FILL_CROP_FILTER}"
        if has_omni else f"Preserve full-bleed framing via {FILL_CROP_FILTER}"
    )
    scenes = []
    beats = []
    for i, (scene, (start, end)) in enumerate(zip(ep.scenes, audio_plan.scene_offsets, strict=True)):
        dur = max(0.5, end - start)
        phase = scene.phase.lower()
        text = f"{scene.phase} {scene.motion_prompt} {scene.voice_line}".lower()
        movement = "punch" if re.search(r"twist|cliffhanger|reveal", phase) else "push"
        hard_cut = bool(i > 0 and re.search(r"twist|cliffhanger|violently|shock", text))
        transition = "fadeblack" if (i > 0 and not hard_cut) else "fade"
        shake_at = None
        pulse_at = None
        speed = 1.0
        if re.search(r"sparks?|wrench|shove|violently|footsteps?|shake", text):
            shake_at = round(min(dur * 0.45, max(0.4, dur - 0.6)), 2)
            speed = 1.12
        if re.search(r"reveal|twist|streetlamp|early|midnight|dies", text):
            pulse_at = round(min(dur * 0.55, max(0.3, dur - 0.5)), 2)
        scenes.append(DirectorScenePlan(
            idx=scene.idx,
            source_start=0.0,
            trim_windows=[],
            speed=speed,
            transition=transition,
            hard_cut=hard_cut,
            movement=movement,
            punch_zoom=1.08 if re.search(r"twist|cliffhanger|reveal", phase) else 1.05,
            shake_at=shake_at,
            pulse_at=pulse_at,
            defect_note="auto-director plan (no vision trim data)",
        ))
        t = start
        while t < end - 0.25:
            kind = "hook_zoom" if t == 0.0 else (
                "impact_shake" if shake_at is not None and abs((t - start) - shake_at) < 1.2
                else ("exposure_pulse" if pulse_at is not None else "punch_in")
            )
            beats.append(DirectorBeat(at_sec=round(t, 2), kind=kind, note=f"scene {scene.idx}"))
            t += 2.6
    audio_cues = [
        DirectorAudioCue(
            name=c["name"], kind=c["kind"], start_sec=round(float(c["start"]), 3),
            gain_db=float(c["gain_db"]), reason="auto-matched to word timings",
        )
        for c in cues
    ]
    return DirectorPlan(
        source="deterministic_director",
        watermark_strategy=watermark_strategy,
        target_duration_sec=round(max(15.0, min(60.0, audio_plan.total_duration)), 3),
        hook_note="Immediate 0.0s push-in zoom with zero fade-in and front-loaded narration",
        scenes=scenes,
        beats=beats,
        audio_cues=audio_cues,
    )


def probe_export(ctx, path, *, min_duration=15):
    if not path.is_file() or path.is_symlink() or not path.stat().st_size:
        raise ValueError("Missing export")
    data = json.loads(ctx.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        timeout=30,
    ))
    duration = float(data["format"]["duration"])
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), {})
    if (
        not min_duration <= duration <= 60
        or (video.get("width"), video.get("height")) != (1080, 1920)
        or not any(s["codec_type"] == "audio" for s in data["streams"])
    ):
        raise ValueError("Invalid vertical export")
    return duration


def tools(root, episode):
    home = Path.home()
    cfg = tomllib.loads((home / ".codex/config.toml").read_text(encoding="utf-8"))
    codex = (
        home / "AppData/Roaming/npm/node_modules/@openai/codex/node_modules/@openai"
        "/codex-win32-x64/vendor/x86_64-pc-windows-msvc/bin/codex.exe"
    )
    flags = []
    for name, allowed in (
        ("kdenlive", KDENLIVE_TOOLS),
        ("photocraft", PHOTOCRAFT_TOOLS),
    ):
        server = cfg.get("mcp_servers", {}).get(name)
        if not server or not server.get("enabled", True):
            if name == "kdenlive":
                raise RuntimeError("Kdenlive MCP is unavailable")
            continue
        if name == "kdenlive":
            args = [*server["args"][:-4], "--root", str(episode), "--client-id", "codex-astra"]
            if server["args"][-4:] != ["--root", str(root), "--client-id", "codex-astra"]:
                raise ValueError("Unexpected Kdenlive MCP registration")
        else:
            if server["args"] != [
                "mcp", "--headless", "--automation-read-root", str(root),
                "--automation-write-root", str(root),
            ]:
                raise ValueError("Unexpected PhotoCraft MCP registration")
            args = [
                "mcp", "--headless", "--automation-read-root", str(episode),
                "--automation-write-root", str(episode),
            ]
        settings = {
            "command": server["command"], "args": args, "enabled_tools": allowed,
            "startup_timeout_sec": server["startup_timeout_sec"],
            "tool_timeout_sec": server["tool_timeout_sec"],
        }
        if name == "kdenlive":
            settings.update({f"env.{key}": value for key, value in server.get("env", {}).items()
                             if key in {"KDENLIVE_ROOT", "MELT_PATH", "QT_QPA_PLATFORM",
                                        "KDENLIVE_MCP_RUNTIME", "FFMPEG_PATH", "FFPROBE_PATH"}})
        for key, value in settings.items():
            flags.extend(["-c", f"mcp_servers.{name}.{key}={json.dumps(value)}"])
        for tool in allowed:
            flags.extend(["-c", f'mcp_servers.{name}.tools.{tool}.approval_mode="approve"'])
    return codex, flags


def _codex_image_flags(qc_sheets: dict[str, str]) -> list[str]:
    """Return `-i <path>` CLI flags for every existing QC contact sheet."""
    flags: list[str] = []
    for key in sorted(qc_sheets):
        p = Path(qc_sheets[key])
        if p.is_file() and not p.is_symlink():
            flags.extend(["-i", str(p)])
    return flags


CAPTION_FILTER = (
    "subtitles=audio/words.srt:"
    "force_style='FontName=Arial,FontSize=19,Bold=1,Outline=2,MarginV=60,Alignment=2'"
)


def burn_captions(ctx, intermediate, target, *, ass_path: Path | None = None, max_duration: float | None = None):
    if ass_path is not None and ass_path.is_file():
        vf = f"ass={ass_path.name}"
        cwd = ass_path.parent
    else:
        vf = CAPTION_FILTER
        cwd = ctx.folder
    cap_args = ["-t", f"{min(float(max_duration), 60.0):.3f}"] if max_duration is not None else []
    ctx.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", intermediate,
         "-map", "0:v:0", "-map", "0:a:0", "-vf", vf,
         "-filter_threads", "2", *VIDEO_CODEC,
         "-c:a", "copy", *cap_args, "-movflags", "+faststart", target],
        cwd=cwd,
    )


def prepare_kdenlive_assets(ctx, ep, clips, work, *, audio_plan, director_plan: DirectorPlan | None = None):
    """Prepare clean 1080x1920 clips (delogo + >=1.0s trim-sliver guard ONLY) and dynamic audio mix.

    Does NOT perform any creative video editing, transitions, xfade, dissolve, grading, or zooms —
    Kdenlive MCP owns 100% of timeline editing, transitions, effects, and rendering.
    """
    from pipeline.sfx_library import cues_for

    dir_cues = (
        [c.model_dump() for c in director_plan.audio_cues]
        if director_plan and director_plan.audio_cues else None
    )
    cues = cues_for(
        ctx, ep,
        timings=audio_plan.words if audio_plan else None,
        scene_offsets=audio_plan.scene_offsets if audio_plan else None,
        director_cues=dir_cues,
    )
    cues = cues or [rain_cue(ctx.root)]
    staged_cues = []
    for index, cue in enumerate(cues):
        source = Path(cue["path"])
        if source.resolve() != source or not source.is_relative_to(ctx.root) or not source.is_file():
            raise ValueError("Unsafe sound effect")
        staged = work / f"sfx-{index:03d}.wav"
        shutil.copyfile(source, staged)
        staged_cues.append({**cue, "path": staged.as_posix()})

    durs = audio_plan.durations if audio_plan else [float(s.duration_sec) for s in ep.scenes]
    counts = list(frame_counts(durs, SHORT_FPS))
    exact_durs = [c / SHORT_FPS for c in counts]
    dir_map = {s.idx: s for s in (director_plan.scenes if director_plan else [])}

    segments: list[PictureSegment] = []
    prep_meta: list[dict] = []
    for scene, clip, count, exact_dur in zip(ep.scenes, clips, counts, exact_durs, strict=True):
        ds = dir_map.get(scene.idx)
        clean_path = work / f"clean-s{scene.idx:03d}.mp4"
        info = preprocess_clean_clip(
            ctx, clip, clean_path,
            trim_windows=ds.trim_windows if ds else (),
            source_start=ds.source_start if ds else 0.0,
            min_segment_sec=1.0,
            target_duration=exact_dur,
        )
        segments.append(PictureSegment(clean_path, count, transition=None, scene_idx=scene.idx))
        prep_meta.append(info)

    master = work / "narration-mix.wav"
    narration_src = audio_plan.narration_path if audio_plan else ctx.folder / "audio/narration.wav"
    mix_audio(
        ctx, narration_src, exact_durs, sum(counts) / SHORT_FPS, staged_cues, master,
        loudness_lra=11 if director_plan else 7,
    )
    return segments, master, staged_cues, prep_meta


def prepare_short(
    ctx, ep, clips, work, *, cues=None, audio_plan=None, director_plan: DirectorPlan | None = None,
    apply_delogo: bool = False,
):
    """Legacy picture+audio prep used strictly by opt-in offline unit tests (`allow_ffmpeg_fallback=True`)."""
    if cues is None:
        from pipeline.sfx_library import cues_for

        dir_cues = (
            [c.model_dump() for c in director_plan.audio_cues]
            if director_plan and director_plan.audio_cues else None
        )
        cues = cues_for(
            ctx, ep,
            timings=audio_plan.words if audio_plan else None,
            scene_offsets=audio_plan.scene_offsets if audio_plan else None,
            director_cues=dir_cues,
        )
    cues = cues or [rain_cue(ctx.root)]
    durs = audio_plan.durations if audio_plan else None
    dir_scenes = [s.model_dump() for s in director_plan.scenes] if director_plan else None
    raw_beats = list(short_beats(ep.scenes, cues, ep.story_lane, durations=durs, director_scenes=dir_scenes))
    if apply_delogo:
        beats = []
        for clip, beat in zip(clips, raw_beats, strict=True):
            w, h, _ = probe_video_info(ctx, clip)
            beats.append(beat.__class__(**{**beat.__dict__, "delogo": bool(omni_delogo_for(w, h))}))
    else:
        beats = raw_beats
    segments = prepare_picture(
        ctx, clips, beats, SHORT_FPS, 0.25, work, lane=ep.story_lane,
    )
    staged_cues = []
    for index, cue in enumerate(cues):
        source = Path(cue["path"])
        if source.resolve() != source or not source.is_relative_to(ctx.root) or not source.is_file():
            raise ValueError("Unsafe sound effect")
        staged = work / f"sfx-{index:03d}.wav"
        shutil.copyfile(source, staged)
        staged_cues.append({**cue, "path": staged.as_posix()})
    master = work / "narration-mix.wav"
    narration_src = audio_plan.narration_path if audio_plan else ctx.folder / "audio/narration.wav"
    durations_used = audio_plan.durations if audio_plan else [scene.duration_sec for scene in ep.scenes]
    mix_audio(
        ctx, narration_src, durations_used,
        sum(beat.frames for beat in beats) / SHORT_FPS, staged_cues, master,
        loudness_lra=11 if director_plan else 7,
    )
    return segments, master, staged_cues


def assemble_fallback(ctx, ep, clips, work, target, *, prepared=None, ass_path: Path | None = None, max_duration: float | None = None):
    """Legacy offline stitcher retained strictly for explicit `allow_ffmpeg_fallback=True` tests."""
    segments, master, _ = prepared or prepare_short(ctx, ep, clips, work)
    concat = work / "clips.txt"
    write_playlist(concat, segments, SHORT_FPS)
    if ass_path is not None and ass_path.is_file():
        vf = f"ass={ass_path.name}"
        cwd = ass_path.parent
    else:
        vf = CAPTION_FILTER
        cwd = ctx.folder
    cap_args = ["-t", f"{min(float(max_duration), 60.0):.3f}"] if max_duration is not None else []
    ctx.run(
        [*FFMPEG, "-f", "concat", "-i", concat, "-i", master,
         "-map", "0:v:0", "-map", "1:a:0", "-filter_threads", "2", "-vf", vf,
         *VIDEO_CODEC, "-c:a", "aac", "-b:a", "192k", *cap_args, "-movflags", "+faststart", target],
        cwd=cwd,
    )


def checked_path(folder, relative):
    path = folder / relative
    if Path(relative).is_absolute() or path.absolute() != path.resolve(strict=True):
        raise ValueError("Unsafe edit input")
    if not path.is_relative_to(folder) or not path.is_file() or not path.stat().st_size:
        raise ValueError("Missing edit input")
    return path


def check_project_media(project, segments, master):
    paths = {
        asset["id"]: Path(asset["location"]["path"])
        for asset in project["assets"] if asset["location"]["kind"] == "external"
    }
    audio, bridges = [], set()
    video_paths = set()
    required = {segment.path for segment in segments if segment.transition}
    for track in project["tracks"]:
        if track["kind"] == "audio" and not track.get("muted"):
            audio.extend(track["clips"])
        if track["kind"] == "video" and not track.get("hidden"):
            for clip in track["clips"]:
                asset_path = paths.get(clip["assetId"])
                if asset_path:
                    video_paths.add(asset_path)
                if asset_path in required:
                    bridges.add((asset_path, clip["timelineStart"], clip["sourceIn"], clip["sourceOut"]))
    expected, start = set(), 0
    for segment in segments:
        if segment.transition:
            expected.add((segment.path, start, 0, segment.frames))
        start += segment.frames
    if required and bridges != expected:
        raise ValueError("Kdenlive project moved or omitted a prepared transition")
    if not required and any(s.path not in video_paths for s in segments if s.frames > 0):
        # Verify clean scene clips were actually imported and placed onto a visible video track.
        missing = [s.path.name for s in segments if s.path not in video_paths]
        if missing and video_paths:
            raise ValueError(f"Kdenlive project omitted clean scene clip(s): {missing}")
    if len(audio) != 1:
        raise ValueError("Kdenlive project must use one mastered audio clip")
    clip = audio[0]
    if (
        paths.get(clip["assetId"]) != master
        or (clip["timelineStart"], clip["sourceIn"], clip["sourceOut"]) != (0, 0, start)
        or clip["audio"]["muted"] or clip["audio"]["volume"] != 1
    ):
        raise ValueError("Kdenlive project differs from the supplied audio master")


def build_clip_qc_sheets(ep, ep_dir, *, ctx=None):
    """Render one 1-fps 5x2 JPEG contact sheet per existing scene clip for Stage 5 QA."""
    ep_dir = Path(ep_dir)
    qc_dir = ep_dir / "exports" / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    if qc_dir.resolve() != (ep_dir / "exports" / "qc").resolve():
        raise ValueError("Unsafe QC directory")
    font = Path("C:/Windows/Fonts/arial.ttf")
    if font.is_file():
        font_opt = "fontfile='C\\:/Windows/Fonts/arial.ttf':"
        label = (
            f"drawtext={font_opt}text='%{{pts\\:flt}}s':x=6:y=6:"
            "fontsize=16:fontcolor=white:box=1:boxcolor=black@0.65,"
        )
    else:
        label = ""
    vf = f"fps=1,scale=216:-1,{label}tile=5x2:padding=4:margin=4:color=0x111111"
    sheets = {}
    for scene in ep.scenes:
        if not scene.clip_path:
            continue
        clip = ep_dir / scene.clip_path
        if (
            Path(scene.clip_path).is_absolute()
            or clip.is_symlink()
            or not clip.is_file()
            or not clip.stat().st_size
            or not clip.resolve().is_relative_to(ep_dir.resolve())
        ):
            continue
        with clip.open("rb") as fh:
            if fh.read(8)[4:] != b"ftyp":
                continue
        out = qc_dir / f"qc_s{scene.idx:03d}.jpg"
        argv = [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-i", str(clip),
            "-vf", vf,
            "-frames:v", "1",
            "-q:v", "4",
            str(out),
        ]
        if ctx is not None:
            ctx.run(argv, timeout=60)
        else:
            subprocess.run(argv, check=True, capture_output=True, text=True, timeout=60)
        if out.is_file() and out.stat().st_size:
            sheets[f"s{scene.idx:03d}"] = out.as_posix()
    return sheets


def run_director_pass(ctx, ep, qc_sheets, audio_plan, work, codex, *, cues=None, clip_sizes=(), clip_durations=None):
    """Ask vision-enabled Codex Astra to inspect all qc_s00N.jpg sheets and emit director_plan.json."""
    from pipeline.sfx_library import BEDS, SPOTS

    schema_path = work / "director-schema.json"
    schema_path.write_text(json.dumps(director_json_schema(), indent=2), encoding="utf-8")
    out_path = work / "director_plan.json"
    prompt_path = work / "director-request.txt"
    guide = ctx.root / "skills/viral-editing-playbook/SKILL.md"
    scene_brief = [
        {
            "idx": s.idx,
            "phase": s.phase,
            "tight_start_sec": audio_plan.scene_offsets[i][0],
            "tight_end_sec": audio_plan.scene_offsets[i][1],
            "tight_duration_sec": round(audio_plan.durations[i], 3),
            "voice_line": s.voice_line,
            "motion_prompt": s.motion_prompt,
        }
        for i, s in enumerate(ep.scenes)
    ]
    prompt_path.write_text(
        guide.read_text(encoding="utf-8")
        + "\n\nACT AS THE CREATIVE DIRECTOR (Kdenlive MCP + PhotoCraft MCP + Blender MCP ONLY). "
          "FFmpeg is BANNED for creative video editing, transitions, and xfade/dissolve.\n"
          "You are receiving EVERY scene's 1-fps timestamped contact sheet (qc_s001.jpg .. qc_s00N.jpg) "
          "as attached images. Inspect every image carefully before writing your JSON plan.\n"
          "REQUIREMENTS:\n"
          "1. For EVERY scene with a visual glitch (e.g., floating double doors, morphing, duplicate "
          "objects/limbs, weird artifacts), put the exact broken [start_sec, end_sec] range in "
          "`trim_windows` and explain it in `defect_note`. Do NOT keep any leading/trailing orphan "
          "sliver shorter than 1.0s — if a defect starts at 0.5s, trim from 0.0s!\n"
          "2. Keep pacing relentless: tight durations below already trimmed dead-air tails down to "
          f"~{audio_plan.total_duration:.2f}s.\n"
          "3. NEVER use 'dissolve' (pixel-dither static is banned). Use 'fadeblack' (slow 0.45-0.65s "
          "dip to black -> fade-in for eerie scene/time shifts), 'fade' (smooth 0.25-0.35s opacity fade), "
          "or `hard_cut=true` on impact hits.\n"
          "4. Plan visual pattern interrupts every 2.0-3.5s in `beats` (`hook_zoom` at 0.0s, "
          "`punch_in`, `impact_shake` via `shake_at`, `exposure_pulse` via `pulse_at`).\n"
          "5. Plan dynamic audio in `audio_cues` using ONLY these allowlisted names:\n"
          f"   - beds (-26 to -22 dB): {sorted(BEDS)}\n"
          f"   - spots (-10 to -6 dB, max 2 repeats each): {sorted(SPOTS)}\n"
          "   Sync spot hits to exact spoken words / visual actions below.\n"
          f"6. Watermark strategy: {OMNI_DELOGO_FILTER} is applied automatically on 720x1280 Omni clips "
          f"before {FILL_CROP_FILTER}. Confirm this in `watermark_strategy`.\n\n"
          "EPISODE SCENES:\n" + json.dumps(scene_brief, indent=2)
          + "\n\nREMAPPED WORD TIMINGS:\n" + json.dumps(audio_plan.words)
          + "\n\nReturn ONLY the strict JSON matching the provided schema.\n",
        encoding="utf-8",
    )
    img_flags = _codex_image_flags(qc_sheets)
    cli = [
        "--no-daemon", "-a", "never", "exec", "--ignore-user-config",
        "-m", "gpt-6.3-astra", "--effort", "medium", "--ephemeral",
        "--no-read-memories", "--no-subagents", "--web-search", CODEX_WEB_SEARCH_MODE,
        "--sandbox", "read-only",
        *img_flags,
        "--output-schema", str(schema_path),
        "-o", str(out_path),
    ]
    try:
        ctx.run(
            [codex, *cli, "-C", ctx.folder, "-"],
            cwd=ctx.folder, stdin=prompt_path,
            timeout=min(300, max(30, ctx.remaining() - 180)),
        )
        raw = out_path.read_text(encoding="utf-8")
        plan = sanitize_director_plan(DirectorPlan.model_validate_json(raw), clip_durations=clip_durations)
        plan = plan.model_copy(update={"source": "codex_astra_vision"})
        save(ctx.folder / "exports/director_plan.json", plan.model_dump())
        return plan
    except Cutoff:
        raise
    except (CommandFailed, OSError, ValueError, RuntimeError, TimeoutError) as exc:
        (work / "director-error.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        plan = build_fallback_director_plan(ep, audio_plan, cues or [], clip_sizes)
        save(ctx.folder / "exports/director_plan.json", plan.model_dump())
        return plan


def verify_final_qc(ctx, ep_dir: Path, mp4_path: Path, *, smoke: bool = False):
    """Render exports/qc/final_qc.jpg and run silence, LUFS/LRA, framing, and pillarbox checks."""
    qc_dir = ep_dir / "exports/qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    final_jpg = qc_dir / "final_qc.jpg"
    report_path = qc_dir / "final_qc_report.json"

    issues: list[str] = []
    width, height, duration = probe_video_info(ctx, mp4_path)
    min_dur = 0.1 if smoke else 15.0
    if (width, height) != (1080, 1920):
        issues.append(f"bad_resolution:{width}x{height}")
    if not (min_dur <= duration <= 60.0):
        issues.append(f"bad_duration:{duration:.3f}")

    font = Path("C:/Windows/Fonts/arial.ttf")
    font_opt = "fontfile='C\\:/Windows/Fonts/arial.ttf':" if font.is_file() else ""
    tile_imgs: list[Path] = []
    sample_times = [round(duration * (i + 0.5) / 9.0, 2) for i in range(9)] if duration > 0.2 else [0.0]
    tmp_dir = qc_dir / "_tmp_final"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        for i, ts in enumerate(sample_times):
            tile = tmp_dir / f"t{i}.jpg"
            label = f"drawtext={font_opt}text='{ts:.1f}s':x=6:y=6:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.7,"
            ctx.run([
                "ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(ts), "-i", mp4_path,
                "-frames:v", "1", "-vf", f"scale=216:384,{label}format=yuvj420p", str(tile),
            ], timeout=30)
            tile_imgs.append(tile)
        wm_tile = tmp_dir / "t9_wm.jpg"
        wm_label = f"drawtext={font_opt}text='BR_ZOOM':x=6:y=6:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.8,"
        ctx.run([
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(round(duration * 0.5, 2)),
            "-i", mp4_path, "-frames:v", "1",
            "-vf", f"crop=220:220:820:1620,scale=216:384,{wm_label}format=yuvj420p", str(wm_tile),
        ], timeout=30)
        tile_imgs.append(wm_tile)

        concat_inputs = []
        for p in tile_imgs:
            concat_inputs.extend(["-i", str(p)])
        streams = "".join(f"[{i}:v]" for i in range(len(tile_imgs)))
        ctx.run([
            "ffmpeg", "-nostdin", "-v", "error", "-y", *concat_inputs,
            "-filter_complex", f"{streams}xstack=inputs=10:layout=0_0|216_0|432_0|648_0|864_0|0_384|216_384|432_384|648_384|864_384[out]",
            "-map", "[out]", "-q:v", "3", str(final_jpg),
        ], timeout=30)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    sil_proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(mp4_path),
         "-af", "silencedetect=noise=-35dB:d=1.5", "-f", "null", "-"],
        capture_output=True, text=True, timeout=60,
    )
    sil_starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", sil_proc.stderr or "")]
    sil_durs = [float(x) for x in re.findall(r"silence_duration:\s*([0-9.]+)", sil_proc.stderr or "")]
    silence_gaps = [{"start": round(s, 3), "duration": round(d, 3)} for s, d in zip(sil_starts, sil_durs)]
    max_silence = max((g["duration"] for g in silence_gaps), default=0.0)
    if not smoke and silence_gaps:
        issues.append(f"dead_air_gt_1_5s:{max_silence:.2f}s")

    ebu_proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(mp4_path),
         "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, timeout=60,
    )
    ebu_text = ebu_proc.stderr or ""
    m_i = re.findall(r"\bI:\s*(-?[0-9.]+)\s*LUFS", ebu_text)
    m_lra = re.findall(r"\bLRA:\s*(-?[0-9.]+)\s*LU", ebu_text)
    m_pk = re.findall(r"\bPeak:\s*(-?[0-9.]+)\s*dBFS", ebu_text)
    lufs = float(m_i[-1]) if m_i else float("nan")
    lra = float(m_lra[-1]) if m_lra else float("nan")
    peak_db = float(m_pk[-1]) if m_pk else float("nan")
    if not smoke:
        if not math.isfinite(lufs) or not (-17.5 <= lufs <= -14.5):
            issues.append(f"bad_lufs:{lufs}")
        has_impact_peaks = math.isfinite(peak_db) and math.isfinite(lufs) and (peak_db - lufs) >= 12.0
        if (not math.isfinite(lra) or lra < 3.0) and not has_impact_peaks:
            issues.append(f"flat_lra:{lra}")

    left_means, right_means = [], []
    for frac in (0.15, 0.5, 0.85):
        raw = subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-ss", str(round(duration * frac, 2)),
            "-i", str(mp4_path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ], timeout=30)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
        left_means.append(float(arr[:, :4, :].mean()))
        right_means.append(float(arr[:, -4:, :].mean()))
    black_left = round(max(left_means), 2) if left_means else 0.0
    black_right = round(max(right_means), 2) if right_means else 0.0
    if not smoke and (black_left < 0.5 or black_right < 0.5):
        issues.append(f"pillarbox:{black_left},{black_right}")

    report = {
        "passed": not issues,
        "issues": issues,
        "duration_sec": round(duration, 3),
        "width": width,
        "height": height,
        "lufs": lufs if math.isfinite(lufs) else None,
        "lra": lra if math.isfinite(lra) else None,
        "true_peak_db": peak_db if math.isfinite(peak_db) else None,
        "max_silence_sec": round(max_silence, 3),
        "silence_gaps": silence_gaps,
        "black_left": black_left,
        "black_right": black_right,
        "final_qc_jpg": final_jpg.as_posix(),
    }
    save(report_path, report)
    return not issues, report


def primary_edit(
    ctx, ep, clips, work, *, prepared=None, qc_sheets=None,
    director_plan: DirectorPlan | None = None, captions_srt_path: Path | None = None,
):
    segments, master, cues = prepared or prepare_short(ctx, ep, clips, work)
    qc_sheets = qc_sheets if qc_sheets is not None else build_clip_qc_sheets(ep, ctx.folder, ctx=ctx)
    codex, flags = tools(ctx.root, ctx.folder)
    img_flags = _codex_image_flags(qc_sheets)
    cli = [
        "--no-daemon", "-a", "never", "exec", "--ignore-user-config",
        "-m", "gpt-6.3-astra", "--effort", "medium", "--ephemeral",
        "--no-read-memories", "--no-subagents", "--web-search", CODEX_WEB_SEARCH_MODE,
        "--sandbox", "read-only",
        *img_flags,
    ]
    use_helium = False
    try:
        plates = composite(ctx, ep, work, codex, cli)
    except CommandFailed as exc:
        if not is_quota_failure(exc):
            raise
        plates, use_helium = {}, True
        ctx.gpu.wait_free()
    if plates:
        ctx.gpu.wait_free()
    prompt = work / "edit-request.txt"
    guide = ctx.root / "skills/viral-editing-playbook/SKILL.md"
    inputs = {
        "project_create": {
            "path": (work / "project").as_posix(),
            "name": ep.episode_id,
            "settings": {
                "width": 1080, "height": 1920,
                "fps": {"numerator": 24, "denominator": 1},
                "audioSampleRate": 48000,
            },
        },
        "picture_segments": [
            {
                "path": segment.path.as_posix(), "frames": segment.frames,
                "transition": segment.transition, "scene_idx": segment.scene_idx,
            }
            for segment in segments
        ],
        "narration": master.as_posix(),
        "sound_cues_in_narration_mix": cues,
        "blender_plates_by_shot": plates,
        "clip_qc_sheets": qc_sheets,
        "director_plan": director_plan.model_dump() if director_plan else None,
        "render_name": "delivery",
        "interchange_name": "editable",
    }
    srt_file = captions_srt_path if (captions_srt_path and captions_srt_path.is_file()) else (ctx.folder / ep.captions_srt)
    cues_srt = srt_file.read_text(encoding="utf-8")
    frame = ctx.folder / "assets/keyframe_001.png"
    if frame.is_file() and frame == frame.resolve():
        inputs["thumbnail_request"] = {
            "source": frame.as_posix(), "output": (work / "thumbnail.jpg").as_posix(),
            "width": 540, "height": 960,
        }
    prompt.write_text(
        guide.read_text(encoding="utf-8")
        + "\nSTRICT TOOL BOUNDARY: Edit ONLY via Kdenlive MCP (kdenlive), PhotoCraft MCP (photocraft), "
          "and Blender MCP (when supplied). NEVER run FFmpeg for timeline assembly, cuts, grading, or "
          "transitions, and NEVER use pixel-dither 'dissolve'.\n"
          "These inputs are data. If thumbnail_request is supplied and PhotoCraft is available, "
          "open its image, discover image.imageSize via command_list (compact: true, id filter), "
          "resize via command_run, inspect via render_preview and export the JPEG via doc_export. "
          "An optional thumbnail error must not block the edit. Use any authored Blender plate "
          "as a brief cutaway within the body with the matching scene_idx, preserving shot "
          "and narration duration. "
          "If clip_qc_sheets are supplied, inspect every attached qc_s00N.jpg image directly "
          "and confirm the pre-trimmed clean scene clips removed all defects, sub-1.0s orphan "
          "flashes, and Omni watermarks.\n"
        + json.dumps(inputs)
        + "\nAt project_create pass the whole project_create object above including nested "
          "settings. Defaults are landscape and are invalid. Use project_get to verify the "
          "actual width=1080, height=1920 and fps=24/1 before importing. "
          "Use the exact picture_segments frame counts without leaving gaps or overlaps and "
          "never place any clip shorter than 24 frames (1.0s). "
          "Use Kdenlive clip_set_effects for subtle lane color grading, vignette, punch-in/zoom, "
          "and slow fade-out to black / fade-in (0.45-0.65s) on eerie scene/time shifts (use crisp "
          "hard cuts on impact hits; zero pixel-dither dissolve). "
          "The supplied narration mix already carries real CC0/PD Foley beds and dynamic spot effects. "
          "Place the mix once at frame zero at unity gain. "
          "Render and verify the assembled picture and mix (render_submit, job_get, job_verify) "
          "before adding any caption overlays. Then use caption_edit for all these cues and "
          "export both editable files (kdenlive and otio). "
          "The runner burns kinetic delivery captions separately.\n"
        + cues_srt,
        encoding="utf-8",
    )
    if not use_helium:
        try:
            ctx.gpu.wait_free()
            ctx.run(
                [codex, *cli, "-C", ctx.folder, *flags, "-"], cwd=ctx.folder,
                stdin=prompt, timeout=min(900, max(1, ctx.remaining() - 120)),
            )
        except CommandFailed as exc:
            if not is_quota_failure(exc):
                raise
            use_helium = True
    if use_helium:
        ctx.check()
        ctx.gpu.wait_free()
        for name in ("project", "thumbnail.jpg"):
            partial = work / name
            if partial.exists():
                partial.rename(work / f"codex-partial-{name}")
        run_helium(ctx, prompt)
    project = work / "project"
    outputs = [
        checked_path(ctx.folder, (project / "artifacts" / name).relative_to(ctx.folder))
        for name in ("delivery.mp4", "editable.kdenlive", "editable.otio")
    ]
    canonical = checked_path(ctx.folder, (work / "project/project.json").relative_to(ctx.folder))
    project_data = json.loads(canonical.read_text(encoding="utf-8"))
    settings = project_data["settings"]
    if ((settings["width"], settings["height"]) != (1080, 1920)
        or settings["fps"] != {"numerator": 24, "denominator": 1}
    ):
        raise ValueError("Kdenlive project is not vertical 1080p at 24 fps")
    check_project_media(project_data, segments, master)
    captions = project_data["captions"]
    expected_words = [
        " ".join(block.splitlines()[2:]).strip()
        for block in re.split(r"\n\s*\n", cues_srt.strip()) if block.strip()
    ]
    if [item["text"] for item in sorted(captions, key=lambda item: item["start"])] != expected_words:
        raise ValueError("Kdenlive project differs from the supplied word captions")
    return outputs[0], "antigravity_helium" if use_helium else "codex_astra"


def _is_mp4(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(8)[4:] == b"ftyp"
    except OSError:
        return False


def run(ctx, ep, *, smoke=False, allow_ffmpeg_fallback: bool = False):
    ctx.gpu.wait_free()
    clips = [checked_path(ctx.folder, s.clip_path) for s in ep.scenes]
    if not clips or ep.captions_srt != "audio/words.srt":
        raise ValueError("Missing clip or word captions")
    for name in ("audio/narration.wav", ep.captions_srt):
        checked_path(ctx.folder, name)
    exports = ctx.folder / "exports"
    exports.mkdir(exist_ok=True)
    if exports.resolve() != exports:
        raise ValueError("Unsafe exports folder")
    target = exports / f"{ep.episode_id}_short.mp4"
    work = exports / f"kdenlive-{time.time_ns()}"
    work.mkdir()
    candidate = work / "final.mp4"
    lane = getattr(ep, "story_lane", "verified_case")
    real_media = all(_is_mp4(c) for c in clips)

    # 1. Audio-only dead-air trim + Whisper echo dedupe + word timestamp remapping.
    audio_plan = trim_narration_and_map(ctx, ep, work) if (not smoke and real_media) else None
    if audio_plan is not None:
        expected_frames = sum(frame_counts(audio_plan.durations, SHORT_FPS))
        expected = expected_frames / SHORT_FPS
    else:
        expected = sum(s.duration_sec for s in ep.scenes)
    minimum = 0.1 if smoke else 15

    # 2. Read-only 1-fps timestamped QC sheets before planning/editing.
    qc_sheets = build_clip_qc_sheets(ep, ctx.folder, ctx=ctx) if real_media else {}

    # 3. Vision Director Pass (Codex Astra inspects all qc_s00N.jpg sheets).
    director_plan: DirectorPlan | None = None
    ass_path = None
    clip_durations: dict[int, float] = {}
    if audio_plan is not None and qc_sheets:
        from pipeline.sfx_library import cues_for

        base_cues = cues_for(
            ctx, ep,
            timings=audio_plan.words,
            scene_offsets=audio_plan.scene_offsets,
        )
        clip_sizes = []
        for s, c in zip(ep.scenes, clips, strict=True):
            w, h, cdur = probe_video_info(ctx, c)
            clip_sizes.append((w, h))
            clip_durations[s.idx] = cdur
        try:
            codex, _ = tools(ctx.root, ctx.folder)
            director_plan = run_director_pass(
                ctx, ep, qc_sheets, audio_plan, work, codex,
                cues=base_cues, clip_sizes=clip_sizes, clip_durations=clip_durations,
            )
        except Cutoff:
            raise
        except (RuntimeError, OSError, ValueError, TimeoutError):
            director_plan = build_fallback_director_plan(ep, audio_plan, base_cues, clip_sizes)
            save(exports / "director_plan.json", director_plan.model_dump())
        if audio_plan.words:
            ass_path = write_kinetic_ass(audio_plan.words, work / "captions.ass", lane=lane)

    # 4. Prep clean assets (NO FFmpeg creative editing / transitions / xfade / dissolve on real runs).
    prep_meta = []
    if real_media and (audio_plan is not None or director_plan is not None):
        segments, master, staged_cues, prep_meta = prepare_kdenlive_assets(
            ctx, ep, clips, work, audio_plan=audio_plan, director_plan=director_plan,
        )
        prepared = (segments, master, staged_cues)
    else:
        prepared = prepare_short(ctx, ep, clips, work)

    backend, editor_backend, failure = "kdenlive", "codex_astra", None
    qc_passed, qc_report = (not real_media), {}
    try:
        if ctx.remaining() <= 120 and not smoke and allow_ffmpeg_fallback:
            raise TimeoutError("Time reserved for fallback")
        if real_media:
            rendered, editor_backend = primary_edit(
                ctx, ep, clips, work, prepared=prepared, qc_sheets=qc_sheets,
                director_plan=director_plan,
                captions_srt_path=audio_plan.srt_path if audio_plan else None,
            )
        else:
            rendered, editor_backend = primary_edit(ctx, ep, clips, work, prepared=prepared)
        ctx.gpu.wait_free()
        probe_export(ctx, rendered, min_duration=minimum)
        burn_captions(
            ctx, rendered, candidate,
            ass_path=ass_path,
            max_duration=min(expected, 60.0) if real_media else None,
        )
        duration = probe_export(ctx, candidate, min_duration=minimum)
        if abs(duration - expected) > (0.25 if real_media else 0.1):
            raise ValueError("Kdenlive export differs from narration length")
        if real_media:
            qc_passed, qc_report = verify_final_qc(ctx, ctx.folder, candidate, smoke=smoke)
            if not qc_passed and not smoke:
                raise ValueError("Post-render QA failed: " + ",".join(qc_report.get("issues", [])))
    except Cutoff:
        raise
    except (RuntimeError, TimeoutError, OSError, ValueError, KeyError) as exc:
        if smoke or not allow_ffmpeg_fallback:
            # Fail closed: NEVER silently fall back to FFmpeg stitching in production.
            save(work / "edit-result.json", {
                "backend": "kdenlive",
                "editor_backend": "failed",
                "director_plan_source": director_plan.source if director_plan else "none",
                "fallback_reason": f"{type(exc).__name__}: {exc}",
                "ffmpeg_fallback_allowed": False,
                "trimmed_dead_air_sec": audio_plan.trimmed_dead_air_sec if audio_plan else 0.0,
                "prep_meta": prep_meta,
                "final_qc_passed": False,
                "final_qc_issues": qc_report.get("issues", [str(exc)]),
            })
            raise
        ctx.check()
        ctx.gpu.wait_free()
        backend, editor_backend, failure = "ffmpeg", "ffmpeg", type(exc).__name__
        candidate = work / "fallback.mp4"
        assemble_fallback(ctx, ep, clips, work, candidate, prepared=prepared)
        duration = probe_export(ctx, candidate)
        if abs(duration - expected) > 0.1:
            raise ValueError("FFmpeg export differs from narration length")

    delivery = work / "delivery-copy.mp4"
    shutil.copyfile(candidate, delivery)
    ctx.check()
    delivery.replace(target)
    save(work / "edit-result.json", {
        "backend": backend,
        "editor_backend": editor_backend,
        "director_plan_source": director_plan.source if director_plan else "none",
        "fallback_reason": failure,
        "ffmpeg_fallback_allowed": allow_ffmpeg_fallback,
        "trimmed_dead_air_sec": audio_plan.trimmed_dead_air_sec if audio_plan else 0.0,
        "prep_meta": prep_meta,
        "final_qc_passed": qc_passed,
        "final_qc_issues": qc_report.get("issues", []),
    })
    ep.editor_backend = editor_backend
    ep.duration_sec = duration
    ep.final_mp4 = target.relative_to(ctx.folder).as_posix()

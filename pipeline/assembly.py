"""Bounded picture and sound assembly shared by Stage 5 and the series stitcher."""

from array import array
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from random import Random
import re
import shutil
import tempfile
import wave


FILL_CROP_FILTER = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
SHORT_FPS = 24
DOCUMENTARY_FPS = 30
SAMPLE_RATE = 48000
FFMPEG = ["ffmpeg", "-nostdin", "-v", "error", "-n"]
VIDEO_CODEC = [
    "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
    "-threads", "3", "-bf", "0", "-video_track_timescale", "24000",
]


@dataclass(frozen=True)
class VisualBeat:
    frames: int
    transition: str = "fade"
    movement: str = ""
    punch_at: float = 0.0


@dataclass(frozen=True)
class PictureSegment:
    path: Path
    frames: int
    transition: str | None = None
    scene_idx: int | None = None


def ensure_rain(root: Path) -> Path:
    """Create a deterministic 60-second, seamless, original mono ambience loop."""
    assets = root / "assets"
    assets.mkdir(exist_ok=True)
    if assets != assets.resolve():
        raise ValueError("Unsafe ambience directory")
    target = assets / "noir_rain_bed.wav"
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError("Invalid ambient rain asset")
    if target.exists():
        return target

    rate = 24000
    length, seam = rate * 60, rate // 2
    rng = Random(809271)
    samples = array("h")
    rain = room = droplet = 0.0
    for _ in range(length + seam):
        white = rng.uniform(-1, 1)
        rain += 0.20 * (white - rain)
        room += 0.017 * (white - room)
        droplet = droplet * 0.87 + (white * 0.28 if rng.random() < 0.012 else 0)
        samples.append(round(32767 * (0.40 * rain + 0.30 * room + droplet)))
    for index in range(seam):
        blend = 0.5 - 0.5 * math.cos(math.pi * index / (seam - 1))
        samples[index] = round((1 - blend) * samples[length + index] + blend * samples[index])
    with tempfile.NamedTemporaryFile(dir=assets, suffix=".wav", delete=False) as file:
        temp = Path(file.name)
    try:
        with wave.open(str(temp), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(samples[:length].tobytes())
        try:
            os.link(temp, target)
        except FileExistsError:
            if target.is_symlink() or not target.is_file():
                raise ValueError("Invalid ambient rain asset")
    finally:
        temp.unlink(missing_ok=True)
    return target


def frame_counts(durations, fps):
    """Round boundaries cumulatively so scene offsets track the original narration."""
    elapsed = previous = 0
    for duration in durations:
        elapsed += duration
        end = round(elapsed * fps)
        if end <= previous:
            raise ValueError("A scene is shorter than one output frame")
        yield end - previous
        previous = end


def short_beats(scenes, cues, lane="verified_case"):
    spot_times = [cue["start"] for cue in cues if cue["kind"] == "spot"]
    elapsed = 0.0
    frames = frame_counts((scene.duration_sec for scene in scenes), SHORT_FPS)
    for index, (scene, count) in enumerate(zip(scenes, frames, strict=True)):
        phase = re.sub(r"[-_]+", " ", getattr(scene, "phase", "").lower())
        motion = getattr(scene, "motion_prompt", "").lower()
        transition, movement = "fade", ""
        if re.search(r"\b(time jump|flashback|flashforward|time skip)\b", phase):
            transition = "fadeblack"
        elif re.search(r"\b(twist|cliffhanger|reversal)\b", phase):
            transition, movement = "slideleft", "punch"
        elif re.search(r"\b(reveal|discovery)\b", phase):
            transition = "smoothleft"
        elif re.search(r"\b(montage|atmosphere|memory)\b", phase):
            transition = "dissolve"
        elif index and index % 2 == 0 and not re.search(r"\b(closing|outro)\b", phase):
            # Generic phase labels still get variety without implying a time jump.
            transition = "smoothleft" if lane == "original_format" else "dissolve"
        if not movement and (
            re.search(r"\b(static|still|tableau|establishing|hold)\b", phase)
            or re.search(r"\b(locked[- ]off|static camera|fixed camera|stationary camera)\b", motion)
        ):
            movement = "push"
        punch_at = min(
            (start - elapsed for start in spot_times if elapsed <= start < elapsed + scene.duration_sec),
            default=0.125,
        )
        yield VisualBeat(count, transition, movement, punch_at)
        elapsed += scene.duration_sec


def _short_look(beat, lane):
    if lane == "original_format":
        grade = "eq=contrast=1.04:saturation=0.99,colorbalance=rs=0.014:bs=-0.012"
    else:
        grade = "eq=contrast=1.06:saturation=0.94,colorbalance=rs=-0.012:bs=0.014"
    filters = [grade, "vignette=angle=PI/7", "noise=alls=3:allf=t+u"]
    if beat.movement == "push":
        zoom = f"1+0.04*min(on/{max(1, beat.frames - 1)},1)"
    elif beat.movement == "punch":
        start = max(0, min(beat.frames - 2, round(beat.punch_at * SHORT_FPS)))
        zoom = f"1+0.06*sin(PI*clip((on-{start})/10,0,1))"
    else:
        return filters
    return [
        f"zoompan=z='{zoom}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':"
        f"d=1:s=1080x1920:fps={SHORT_FPS}", *filters,
    ]


def _render_shot(ctx, clip, beat, fps, work, index, before, after, lane, final):
    stem = work / f"shot-{index:03d}"
    filters = [FILL_CROP_FILTER, f"fps={fps}", "setsar=1", f"tpad=stop_mode=clone:stop={beat.frames}"]
    if lane:
        filters.extend(_short_look(beat, lane))
        if final:
            fade = min(round(0.5 * fps), beat.frames // 2)
            if fade > 1:
                filters.append(f"fade=t=out:s={beat.frames-fade}:n={fade-1}")
    elif index:
        filters.append(
            f"drawtext=text='PART {index+1:02d}':fontfile=divider.ttf:fontsize=35:"
            "fontcolor=white:borderw=1:bordercolor=black@0.65:"
            "box=1:boxcolor=black@0.40:boxborderw=10:x=60:y=125:"
            "alpha='min(1,max(0,min(5*(t-0.2),5*(1.65-t))))':enable='between(t,0.2,1.65)'"
        )
    borders = [border for border in (before, beat.frames - after) if 0 < border < beat.frames]
    body = beat.frames - before - after
    segment_args = []
    if borders:
        segment_args = [
            "-force_key_frames", ",".join(f"{frame / fps:.8f}" for frame in borders),
            "-f", "segment", "-segment_frames", ",".join(map(str, borders)),
            "-segment_format", "mp4", "-segment_format_options", "video_track_timescale=24000",
            "-reset_timestamps", "1",
        ]
    pattern = stem.with_name(stem.name + "-%02d.mp4") if borders else stem.with_suffix(".mp4")
    ctx.run([
        *FFMPEG, "-threads", "2", "-i", clip, "-an", "-filter_threads", "2",
        "-vf", ",".join(filters), "-frames:v", str(beat.frames), *VIDEO_CODEC,
        *segment_args, pattern,
    ], cwd=work)
    segments = (
        iter(stem.with_name(f"{stem.name}-{n:02d}.mp4") for n in range(len(borders) + 1))
        if borders else iter((pattern,))
    )
    head = next(segments) if before else None
    center = PictureSegment(next(segments), body, scene_idx=index + 1)
    tail = next(segments) if after else None
    return head, center, tail


def _render_transition(ctx, previous, current, half, fps, style, duration, target):
    common = f"settb=1/{fps},setpts=N,format=yuv444p"
    graph = (
        f"[0:v]{common},tpad=stop_mode=clone:stop={half}[left];"
        f"[1:v]{common},tpad=start_mode=clone:start={half}[right];"
        f"[left][right]xfade=transition={style}:duration={duration:.6g}:offset=0[v]"
    )
    ctx.run([
        *FFMPEG, "-threads", "2", "-i", previous, "-threads", "2", "-i", current,
        "-filter_complex_threads", "2", "-filter_complex", graph, "-map", "[v]", "-an",
        "-frames:v", str(2 * half), *VIDEO_CODEC, target,
    ])
    return PictureSegment(target, 2 * half, style)


def prepare_picture(ctx, clips, beats, fps, fade_duration, work, *, lane=None):
    """Render short transition bridges separately to mean at most two active sources."""
    beats = list(beats)
    nominal_half = round(fade_duration * fps / 2)
    boundaries = [0]
    for previous, current in zip(beats, beats[1:]):
        boundaries.append(min(nominal_half, (previous.frames - 1) // 2, (current.frames - 1) // 2))
    boundaries.append(0)
    segments, last_tail = [], None
    for index, (clip, beat) in enumerate(zip(clips, beats, strict=True)):
        before, after = boundaries[index:index + 2]
        head, center, tail = _render_shot(
            ctx, clip, beat, fps, work, index, before, after, lane, index == len(beats) - 1,
        )
        if before:
            target = work / f"transition-{index:03d}-{beat.transition}.mp4"
            segments.append(_render_transition(
                ctx, last_tail, head, before, fps, beat.transition, 2 * before / fps, target,
            ))
            last_tail.unlink()
            head.unlink()
        segments.append(center)
        last_tail = tail
    return segments


def write_playlist(path, segments, fps):
    start_us = elapsed = 0
    entries = []
    for segment in segments:
        elapsed += segment.frames
        end_us = round(1_000_000 * elapsed / fps)
        entries += [f"file {segment.path.name}\n", f"duration {(end_us-start_us)/1_000_000:.6f}\n"]
        start_us = end_us
    path.write_text("".join(entries), encoding="ascii")


def _narration_filters(durations, final_duration, input_index=0):
    """Fade scene edges in place and leave each narration line at its original time."""
    total = round(final_duration * SAMPLE_RATE)
    labels = [f"source{i}" for i in range(len(durations))]
    filters = [
        f"[{input_index}:a]aresample={SAMPLE_RATE},aformat=channel_layouts=stereo,"
        f"apad,atrim=end_sample={total},asplit={len(labels)}"
        + "".join(f"[{label}]" for label in labels)
    ]
    start = 0.0
    for i, (label, seconds) in enumerate(zip(labels, durations, strict=True)):
        first = round(start * SAMPLE_RATE)
        start += seconds
        last = total if i == len(labels) - 1 else round(start * SAMPLE_RATE)
        fade = min(round(0.08 * SAMPLE_RATE), (last - first) // 3)
        piece = f"[{label}]atrim=start_sample={first}:end_sample={last},asetpts=PTS-STARTPTS"
        if i and fade:
            piece += f",afade=t=in:ss=0:ns={fade}"
        if i < len(labels) - 1 and fade:
            piece += f",afade=t=out:ss={last-first-fade}:ns={fade}"
        filters.append(f"{piece}[voice{i}]")
    filters.append(
        "".join(f"[voice{i}]" for i in range(len(labels))) + f"concat=n={len(labels)}:v=0:a=1[voice]"
    )
    return filters


def _master_audio(ctx, mixed, target, work):
    loudness = "loudnorm=I=-16:TP=-1.5:LRA=7"
    ctx.run([
        *FFMPEG, "-i", mixed, "-af", f"{loudness}:print_format=json:stats_file=loudness.json",
        "-f", "null", "-",
    ], cwd=work)
    stats = json.loads((work / "loudness.json").read_text(encoding="utf-8"))
    values = [float(stats[f"input_{key}"]) for key in ("i", "tp", "lra", "thresh")]
    # Without speech in short fixtures, keep quiet ambience at its authored level.
    args = []
    if all(map(math.isfinite, values)) and values[0] > -34:
        measured = ":".join(f"measured_{key}={value}" for key, value in zip(
            ("I", "TP", "LRA", "thresh"), values, strict=True,
        ))
        args = ["-af", f"{loudness}:{measured}:offset={float(stats['target_offset'])}:linear=true"]
    ctx.run([*FFMPEG, "-i", mixed, *args, "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s24le", target])


def mix_audio(ctx, narration, durations, duration, cues, target, *, final_fade=True):
    """Loop ambience, place and duck spot effects, then master the combined audio."""
    inputs = ["-i", narration]
    filters = _narration_filters(durations, duration)
    cue_tracks = []
    for index, cue in enumerate(cues, 1):
        if cue["kind"] == "bed":
            inputs += ["-stream_loop", "-1"]
        inputs += ["-i", cue["path"]]
        delay = round(cue["start"] * SAMPLE_RATE)
        filters.append(
            f"[{index}:a]aresample={SAMPLE_RATE},aformat=channel_layouts=stereo,"
            f"volume={cue['gain_db']}dB,adelay={delay}S:all=1,"
            f"apad,atrim=duration={duration:.9f}[cue{index}]"
        )
        cue_tracks.append(f"[cue{index}]")
    filters += [
        f"{''.join(cue_tracks)}amix=inputs={len(cue_tracks)}:duration=first:normalize=0[effects]",
        "[voice]asplit=2[dry][key]",
        "[effects][key]sidechaincompress=threshold=0.055:ratio=3:attack=12:release=180[ducked]",
    ]
    fade = min(0.5, duration / 2, durations[-1] / 2)
    output = "[dry][ducked]amix=inputs=2:duration=first:normalize=0"
    if final_fade:
        output += f",afade=t=out:st={duration-fade:.9f}:d={fade:.9f}"
    filters.append(output + "[mix]")
    with tempfile.TemporaryDirectory(dir=target.parent, ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        mixed = work / "premaster.wav"
        ctx.run([
            *FFMPEG, *inputs, "-filter_complex_threads", "2", "-filter_complex", ";".join(filters),
            "-map", "[mix]", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_f32le", mixed,
        ])
        _master_audio(ctx, mixed, target, work)


def rain_cue(root):
    return {
        "path": str(ensure_rain(root)), "kind": "bed", "name": "noir_rain_bed",
        "start": 0.0, "gain_db": -24,
    }


def assemble_documentary(ctx, parts: list[tuple[Path, float]], target: Path) -> float:
    """Stitch approved portrait pictures while mastering the original clean narration."""
    if not parts:
        raise ValueError("No documentary parts")
    target = target.absolute()
    fps = DOCUMENTARY_FPS
    paths, durations = zip(*parts, strict=True)
    counts = list(frame_counts(durations, fps))
    duration = sum(counts) / fps
    with tempfile.TemporaryDirectory(dir=target.parent, ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        if len(parts) > 1:
            shutil.copyfile(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts/arial.ttf",
                            work / "divider.ttf")
        beats = [VisualBeat(count) for count in counts]
        segments = prepare_picture(ctx, paths, beats, fps, 0.4, work)
        playlist = work / "picture.txt"
        write_playlist(playlist, segments, fps)
        audio_paths = []
        for index, ((path, _), count) in enumerate(zip(parts, counts, strict=True)):
            narration = path.parent.parent / "audio/narration.wav"
            if narration.resolve() != narration.absolute() or not narration.is_file():
                raise ValueError("Missing original part narration")
            audio = work / f"voice-{index:03d}.wav"
            ctx.run([
                *FFMPEG, "-i", narration, "-af", f"apad,atrim=duration={count/fps:.9f}",
                "-ar", str(SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s24le", audio,
            ])
            audio_paths.append(audio)
        audio_playlist = work / "voice.txt"
        audio_playlist.write_text("".join(f"file {path.name}\n" for path in audio_paths), encoding="ascii")
        full_narration, master = work / "narration.wav", work / "master.wav"
        ctx.run([*FFMPEG, "-f", "concat", "-i", audio_playlist, "-c:a", "copy", full_narration])
        mix_audio(
            ctx, full_narration, [count / fps for count in counts], duration,
            [rain_cue(ctx.root)], master,
        )
        candidate = work / "documentary.mp4"
        ctx.run([
            *FFMPEG, "-f", "concat", "-i", playlist, "-i", master,
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
            "-b:a", "192k", "-movflags", "+faststart", candidate,
        ])
        probe = json.loads(ctx.run(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", candidate],
            timeout=30,
        ))
        measured = float(probe["format"]["duration"])
        video = next((item for item in probe["streams"] if item["codec_type"] == "video"), {})
        if (
            not math.isfinite(measured) or abs(measured - duration) > 0.075
            or (video.get("width"), video.get("height")) != (1080, 1920)
            or not any(item["codec_type"] == "audio" for item in probe["streams"])
        ):
            raise ValueError("Invalid documentary export")
        ctx.check()
        candidate.replace(target)
    return measured

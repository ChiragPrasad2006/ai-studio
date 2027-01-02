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
import subprocess
import tempfile
import wave


FILL_CROP_FILTER = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
OMNI_DELOGO_FILTER = "delogo=x=574:y=1134:w=52:h=52"
SHORT_FPS = 24
DOCUMENTARY_FPS = 30
SAMPLE_RATE = 48000
FFMPEG = ["ffmpeg", "-nostdin", "-v", "error", "-n"]
VIDEO_CODEC = [
    "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
    "-threads", "3", "-bf", "0", "-video_track_timescale", "24000",
]

STOP_WORDS = {
    "a", "an", "and", "as", "at", "but", "by", "for", "he", "her", "his",
    "in", "is", "it", "of", "on", "or", "so", "the", "to", "us", "was", "with",
}
CRIMSON_POWER_RE = re.compile(
    r"^(violently|dies|dead|blood|scream|screams|massive|footsteps|shake|shove|"
    r"warning|curse|kill|killed|never|stop|terror|shadow|colossal|nightmare|shatter)$",
    re.I,
)
AMBER_POWER_RE = re.compile(
    r"^(seven|minutes|fast|thirty|thirty-one|midnight|early|keep|clock|tower|"
    r"belfry|brass|gears|wrench|sparks|streetlamp|streetlamps|watchmaker|secret|"
    r"twist|suddenly|locked|locks|scratched|words|lantern|hands|fix|quits|council)$",
    re.I,
)


@dataclass(frozen=True)
class VisualBeat:
    frames: int
    transition: str = "fade"
    movement: str = ""
    punch_at: float = 0.0
    trim_windows: tuple[tuple[float, float], ...] = ()
    speed: float = 1.0
    source_start: float = 0.0
    bridge_image: str = ""
    shake_at: float | None = None
    pulse_at: float | None = None
    delogo: bool = False
    hard_cut: bool = False
    punch_zoom: float = 1.0


@dataclass(frozen=True)
class PictureSegment:
    path: Path
    frames: int
    transition: str | None = None
    scene_idx: int | None = None


@dataclass(frozen=True)
class TightAudioPlan:
    narration_path: Path
    durations: list[float]
    total_duration: float
    words: list[dict]
    scene_offsets: list[tuple[float, float]]
    trimmed_dead_air_sec: float
    srt_path: Path
    timings_path: Path


def omni_delogo_for(width: int, height: int) -> str:
    """Return the calibrated bottom-right Omni star delogo filter for 720x1280 clips."""
    if (width, height) == (720, 1280):
        return OMNI_DELOGO_FILTER
    return ""


def probe_video_info(ctx, path: Path) -> tuple[int, int, float]:
    """Return (width, height, duration_sec) for a video file."""
    output = ctx.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:format=duration",
         "-of", "json", path],
        timeout=20,
    )
    data = json.loads(output)
    stream = (data.get("streams") or [{}])[0]
    width = int(stream.get("width", 0))
    height = int(stream.get("height", 0))
    duration = float((data.get("format") or {}).get("duration", 0.0))
    return width, height, duration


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


def _norm_word(word: str) -> str:
    return re.sub(r"[^a-z0-9'-]+", "", word.lower()).strip("'-")


def dedupe_whisper_echoes(words: list[dict]) -> list[dict]:
    """Remove low-confidence duplicate trailing Whisper echo tokens like 'Square. Square.'."""
    cleaned: list[dict] = []
    for item in words:
        raw = str(item.get("word", "")).strip()
        if not raw:
            continue
        norm = _norm_word(raw)
        prob = float(item.get("probability", 1.0))
        if cleaned and norm and _norm_word(str(cleaned[-1]["word"])) == norm:
            prev_end = float(cleaned[-1].get("end", 0.0))
            cur_start = float(item.get("start", prev_end))
            if prob < 0.25 or (cur_start - prev_end <= 0.15 and raw.endswith(".")):
                continue
        cleaned.append(dict(item))
    return cleaned


def _format_srt_time(seconds: float) -> str:
    ms = max(0, round(seconds * 1000))
    hrs, ms = divmod(ms, 3_600_000)
    mins, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _format_ass_time(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    hrs, cs = divmod(cs, 360_000)
    mins, cs = divmod(cs, 6000)
    secs, cs = divmod(cs, 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def chunk_caption_words(words: list[dict], *, max_words: int = 3) -> list[list[dict]]:
    """Group timed words into punchy 2-3 word phrases without orphan stop-words."""
    items = dedupe_whisper_echoes(words)
    # Merge hyphen continuation fragments like ("thirty", "-one") -> ("thirty-one").
    merged: list[dict] = []
    for item in items:
        text = str(item.get("word", "")).strip()
        if merged and text.startswith("-") and len(text) > 1:
            merged[-1] = {
                **merged[-1],
                "word": f"{merged[-1]['word']}{text}",
                "end": max(float(merged[-1].get("end", 0.0)), float(item.get("end", 0.0))),
            }
        else:
            merged.append(item)

    chunks: list[list[dict]] = []
    current: list[dict] = []
    for idx, item in enumerate(merged):
        current.append(item)
        text = str(item["word"]).strip()
        ends_clause = bool(re.search(r"[.!?…,;:—]$", text))
        next_gap = (
            float(merged[idx + 1]["start"]) - float(item["end"])
            if idx + 1 < len(merged) else 9.0
        )
        norm = _norm_word(text)
        # Never strand a stop word alone at the end of a phrase unless sentence ended.
        if ends_clause and not (len(current) == 1 and norm in STOP_WORDS):
            chunks.append(current)
            current = []
        elif len(current) >= max_words:
            if norm in STOP_WORDS and idx + 1 < len(merged) and next_gap < 0.35:
                # Move the trailing stop word into the next chunk instead of stranding it.
                trailing = current.pop()
                if current:
                    chunks.append(current)
                current = [trailing]
            else:
                chunks.append(current)
                current = []
        elif next_gap >= 0.42 and len(current) >= 2:
            chunks.append(current)
            current = []
    if current:
        if (
            chunks
            and len(current) == 1
            and _norm_word(str(current[0]["word"])) in STOP_WORDS
            and len(chunks[-1]) < 4
        ):
            chunks[-1].extend(current)
        else:
            chunks.append(current)
    return chunks


def _escape_ass(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def write_kinetic_ass(words: list[dict], out_ass: Path, *, lane: str = "original_format") -> Path:
    """Write a bold kinetic 2-3 word ASS caption track with power-word color pops."""
    chunks = chunk_caption_words(words)
    amber = "&H006DB8E8&" if lane == "original_format" else "&H00D4B07A&"
    crimson = "&H004848FF&"
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1080\n"
        "PlayResY: 1920\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,58,&H00FFFFFF,&H0000FFFF,&H00101010,&H80000000,"
        "-1,0,0,0,100,100,1,0,1,5,2,2,90,90,340,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [header]
    for ci, chunk in enumerate(chunks):
        start = float(chunk[0]["start"])
        end = float(chunk[-1]["end"])
        if ci + 1 < len(chunks):
            next_start = float(chunks[ci + 1][0]["start"])
            end = min(max(end + 0.08, start + 0.25), next_start)
        else:
            end = max(end + 0.16, start + 0.35)
        styled_words = []
        for item in chunk:
            raw = str(item["word"]).strip().upper()
            norm = _norm_word(str(item["word"]))
            is_allcaps_src = str(item["word"]).isupper() and len(norm) >= 3
            escaped = _escape_ass(raw)
            if CRIMSON_POWER_RE.match(norm):
                styled_words.append(rf"{{\c{crimson}}}{escaped}{{\c&H00FFFFFF&}}")
            elif AMBER_POWER_RE.match(norm) or norm.isdigit() or is_allcaps_src:
                styled_words.append(rf"{{\c{amber}}}{escaped}{{\c&H00FFFFFF&}}")
            else:
                styled_words.append(escaped)
        pop = r"{\fscx108\fscy108\t(0,90,\fscx100\fscy100)}"
        lines.append(
            f"Dialogue: 0,{_format_ass_time(start)},{_format_ass_time(end)},Default,,0,0,0,,"
            f"{pop}{' '.join(styled_words)}\n"
        )
    out_ass.write_text("".join(lines), encoding="utf-8")
    return out_ass


def _detect_silences(wav_path: Path, noise_db: float = -35.0, min_dur: float = 0.15) -> list[tuple[float, float]]:
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(wav_path),
         "-af", f"silencedetect=noise={noise_db}dB:d={min_dur}", "-f", "null", "-"],
        capture_output=True, text=True, timeout=30,
    )
    stderr = proc.stderr or ""
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", stderr)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", stderr)]
    pairs: list[tuple[float, float]] = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else 1e9
        if e > s:
            pairs.append((s, e))
    return pairs


def _wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wav:
        return wav.getnframes() / float(wav.getframerate())


def trim_narration_and_map(
    ctx,
    ep,
    work: Path,
    *,
    max_lead_sec: float = 0.06,
    max_tail_sec: float = 0.25,
    final_tail_sec: float = 0.50,
    max_gap_sec: float = 0.35,
) -> TightAudioPlan:
    """Trim dead-air tails and long internal pauses per scene, remapping word timings."""
    timings_file = ctx.folder / "audio/timings.json"
    raw_words: list[dict] = []
    if timings_file.is_file() and timings_file.resolve() == timings_file.absolute():
        raw_words = json.loads(timings_file.read_text(encoding="utf-8")).get("words", [])
    clean_words = dedupe_whisper_echoes(raw_words)

    scene_raw_starts: list[float] = []
    acc = 0.0
    for scene in ep.scenes:
        scene_raw_starts.append(acc)
        acc += float(scene.duration_sec)
    raw_total = acc

    trimmed_files: list[Path] = []
    durations: list[float] = []
    scene_offsets: list[tuple[float, float]] = []
    remapped_words: list[dict] = []
    new_elapsed = 0.0

    for i, scene in enumerate(ep.scenes):
        orig_dur = float(scene.duration_sec)
        raw_start = scene_raw_starts[i]
        raw_end = raw_start + orig_dur
        wav_path = ctx.folder / (getattr(scene, "audio_path", "") or f"audio/s{getattr(scene, 'idx', i + 1):03d}.wav")
        if not wav_path.is_file() or wav_path.is_symlink():
            # Fallback for unit tests that only supply narration.wav.
            durations.append(orig_dur)
            scene_offsets.append((new_elapsed, new_elapsed + orig_dur))
            for w in clean_words:
                ws = float(w["start"])
                if raw_start - 0.15 <= ws < raw_end:
                    remapped_words.append({
                        **w,
                        "start": round(new_elapsed + max(0.0, ws - raw_start), 3),
                        "end": round(new_elapsed + max(0.02, float(w["end"]) - raw_start), 3),
                    })
            new_elapsed += orig_dur
            continue

        file_dur = _wav_duration(wav_path)
        silences = _detect_silences(wav_path, noise_db=-35.0, min_dur=0.15)
        # Find active speech bounds inside this scene wav.
        speech_start = 0.0
        speech_end = file_dur
        for s_start, s_end in silences:
            if s_start <= 0.05 and s_end < file_dur:
                speech_start = max(speech_start, s_end)
            if s_end >= file_dur - 0.05:
                speech_end = min(speech_end, s_start)
        if speech_end <= speech_start + 0.1:
            speech_start, speech_end = 0.0, min(orig_dur, file_dur)

        lead = max(0.0, speech_start - max_lead_sec)
        tail_pad = final_tail_sec if i == len(ep.scenes) - 1 else max_tail_sec
        tail_end = min(file_dur, speech_end + tail_pad)

        # Build kept audio segments inside [lead, tail_end], clamping internal silences > max_gap_sec.
        keep_ranges: list[tuple[float, float]] = []
        cursor = lead
        for s_start, s_end in silences:
            if s_end <= cursor or s_start >= tail_end:
                continue
            ov_start = max(s_start, cursor)
            ov_end = min(s_end, tail_end)
            gap = ov_end - ov_start
            if gap > max_gap_sec + 0.06 and ov_start > speech_start + 0.08 and ov_end < speech_end - 0.08:
                keep_end = ov_start + max_gap_sec * 0.5
                resume_at = ov_end - max_gap_sec * 0.5
                if keep_end > cursor + 0.02:
                    keep_ranges.append((cursor, keep_end))
                cursor = resume_at
        if tail_end > cursor + 0.02:
            keep_ranges.append((cursor, tail_end))
        if not keep_ranges:
            keep_ranges = [(0.0, min(orig_dur, file_dur))]

        # Extract & concat kept chunks into scene tight wav.
        seg_filter_parts = []
        seg_labels = []
        for si, (rs, re_) in enumerate(keep_ranges):
            seg_filter_parts.append(
                f"[0:a]atrim=start={rs:.4f}:end={re_:.4f},asetpts=PTS-STARTPTS[k{si}]"
            )
            seg_labels.append(f"[k{si}]")
        if len(seg_labels) > 1:
            fc = ";".join(seg_filter_parts) + f";{''.join(seg_labels)}concat=n={len(seg_labels)}:v=0:a=1[out]"
            map_arg = "[out]"
        else:
            fc = seg_filter_parts[0].replace("[k0]", "[out]")
            map_arg = "[out]"
        tight_scene_wav = work / f"tight-s{scene.idx:03d}.wav"
        ctx.run([
            *FFMPEG, "-i", wav_path, "-filter_complex", fc, "-map", map_arg,
            "-ar", str(SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s24le", tight_scene_wav,
        ])
        new_dur = _wav_duration(tight_scene_wav)
        trimmed_files.append(tight_scene_wav)
        durations.append(new_dur)
        scene_offsets.append((round(new_elapsed, 4), round(new_elapsed + new_dur, 4)))

        def map_local(t_local: float) -> float:
            acc_kept = 0.0
            for rs, re_ in keep_ranges:
                if t_local <= rs:
                    return acc_kept
                if t_local <= re_:
                    return acc_kept + (t_local - rs)
                acc_kept += re_ - rs
            return acc_kept

        # Collect words belonging to this scene (assign Whisper lead-in words to the scene closest).
        lo_bound = raw_start - 0.55 if i > 0 else -0.1
        hi_bound = raw_end - 0.55 if i < len(ep.scenes) - 1 else raw_end + 0.5
        for w in clean_words:
            ws = float(w["start"])
            we = float(w["end"])
            if not (lo_bound <= ws < hi_bound):
                continue
            local_s = max(0.0, ws - raw_start)
            local_e = max(local_s + 0.03, we - raw_start)
            ms = new_elapsed + map_local(local_s)
            me = new_elapsed + map_local(local_e)
            me = max(ms + 0.04, min(new_elapsed + new_dur, me))
            remapped_words.append({**w, "start": round(ms, 3), "end": round(me, 3)})
        new_elapsed += new_dur

    srt_path = work / "tight_words.srt"
    srt_lines = []
    for idx, w in enumerate(remapped_words, 1):
        srt_lines.append(
            f"{idx}\n{_format_srt_time(w['start'])} --> {_format_srt_time(w['end'])}\n{w['word']}\n\n"
        )
    srt_path.write_text("".join(srt_lines), encoding="utf-8")

    timings_path = work / "tight_timings.json"
    timings_path.write_text(
        json.dumps({"duration": round(new_elapsed, 4), "words": remapped_words}, indent=2),
        encoding="utf-8",
    )

    if len(trimmed_files) == len(ep.scenes) and trimmed_files:
        concat_txt = work / "tight_voice.txt"
        concat_txt.write_text("".join(f"file {p.name}\n" for p in trimmed_files), encoding="ascii")
        narration_path = work / "tight-narration.wav"
        ctx.run([*FFMPEG, "-f", "concat", "-i", concat_txt, "-c:a", "copy", narration_path])
        total_duration = _wav_duration(narration_path)
    else:
        narration_path = ctx.folder / "audio/narration.wav"
        total_duration = sum(durations)

    return TightAudioPlan(
        narration_path=narration_path,
        durations=durations,
        total_duration=total_duration,
        words=remapped_words,
        scene_offsets=scene_offsets,
        trimmed_dead_air_sec=round(max(0.0, raw_total - total_duration), 3),
        srt_path=srt_path,
        timings_path=timings_path,
    )


ALLOWED_TRANSITIONS = {"fade", "fadeblack", "smoothleft", "slideleft"}


def normalize_transition(style: str) -> str:
    """Ban legacy pixel-dither 'dissolve' everywhere; map it to clean 'fadeblack'."""
    value = str(style or "fade").strip().lower()
    if value == "dissolve":
        return "fadeblack"
    return value if value in ALLOWED_TRANSITIONS else "fade"


def sanitize_trim_segments(
    clip_duration: float,
    trim_windows: list[list[float]] | tuple[tuple[float, float], ...],
    *,
    source_start: float = 0.0,
    min_segment_sec: float = 1.0,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Return (expanded_trim_windows, kept_ranges) with no orphan sliver < min_segment_sec.

    Example: on a 10s clip, trim [0.5, 4.8] leaves a 0.5s leading sliver (< 1.0s),
    so it expands to trim [0.0, 4.8] and keeps [(4.8, 10.0)].
    """
    dur = max(0.0, float(clip_duration))
    start = max(0.0, min(float(source_start), max(0.0, dur - 0.1)))
    raw: list[tuple[float, float]] = []
    for w in trim_windows or ():
        if len(w) != 2:
            continue
        ws = max(start, min(dur, float(w[0])))
        we = max(start, min(dur, float(w[1])))
        if we > ws + 0.02:
            raw.append((ws, we))
    if not raw:
        return [], [(start, dur)] if dur > start else []

    merged: list[tuple[float, float]] = []
    for ws, we in sorted(raw):
        if merged and ws <= merged[-1][1] + 0.05:
            merged[-1] = (merged[-1][0], max(merged[-1][1], we))
        else:
            merged.append((ws, we))

    # Build candidate kept intervals, dropping any orphan sliver shorter than min_segment_sec.
    kept: list[tuple[float, float]] = []
    cursor = start
    for ws, we in merged:
        if ws - cursor >= min_segment_sec:
            kept.append((round(cursor, 3), round(ws, 3)))
        cursor = max(cursor, we)
    if dur - cursor >= min_segment_sec:
        kept.append((round(cursor, 3), round(dur, 3)))

    # If every segment was swallowed, fall back to the single longest non-trimmed segment.
    if not kept:
        fallback_candidates: list[tuple[float, float]] = []
        cursor = start
        for ws, we in merged:
            if ws > cursor:
                fallback_candidates.append((cursor, ws))
            cursor = max(cursor, we)
        if dur > cursor:
            fallback_candidates.append((cursor, dur))
        if fallback_candidates:
            best = max(fallback_candidates, key=lambda r: r[1] - r[0])
            kept = [(round(best[0], 3), round(best[1], 3))]
        else:
            kept = [(round(start, 3), round(dur, 3))]

    # Recompute exact expanded trim windows as the complement of kept ranges within [0, dur].
    expanded_trims: list[tuple[float, float]] = []
    c = 0.0
    for ks, ke in kept:
        if ks > c + 0.02:
            expanded_trims.append((round(c, 3), round(ks, 3)))
        c = ke
    if dur > c + 0.02:
        expanded_trims.append((round(c, 3), round(dur, 3)))
    return expanded_trims, kept


def preprocess_clean_clip(
    ctx,
    clip: Path,
    target: Path,
    *,
    trim_windows: list[list[float]] | tuple[tuple[float, float], ...] = (),
    source_start: float = 0.0,
    min_segment_sec: float = 1.0,
    target_duration: float | None = None,
) -> dict:
    """Prep a clean 1080x1920 24fps clip for Kdenlive MCP (NO transitions, NO grading, NO xfade).

    Applies only Omni 720x1280 corner delogo (if needed), full-bleed 1080x1920 crop,
    and defect trim-sliver sanitization (>= 1.0s kept segments).
    """
    w, h, clip_dur = probe_video_info(ctx, clip)
    expanded_trims, kept = sanitize_trim_segments(
        clip_dur, trim_windows, source_start=source_start, min_segment_sec=min_segment_sec,
    )
    delogo = omni_delogo_for(w, h)
    base_vf = ([delogo] if delogo else []) + [FILL_CROP_FILTER, f"fps={SHORT_FPS}", "setsar=1"]
    if target_duration is not None and target_duration > 0:
        out_frames = max(1, round(target_duration * SHORT_FPS))
        base_vf.append(f"tpad=stop_mode=clone:stop={out_frames}")
    else:
        out_frames = None

    if kept and kept != [(0.0, round(clip_dur, 3))] and not (
        len(kept) == 1 and abs(kept[0][0]) < 0.05 and abs(kept[0][1] - clip_dur) < 0.05
    ):
        parts, labels = [], []
        for idx, (ks, ke) in enumerate(kept):
            parts.append(f"[0:v]trim=start={ks:.3f}:end={ke:.3f},setpts=PTS-STARTPTS[k{idx}]")
            labels.append(f"[k{idx}]")
        if len(labels) > 1:
            fc = ";".join(parts) + f";{''.join(labels)}concat=n={len(labels)}:v=1:a=0[clean];[clean]{','.join(base_vf)}[v]"
        else:
            fc = parts[0].replace("[k0]", "[clean]") + f";[clean]{','.join(base_vf)}[v]"
        argv = [*FFMPEG, "-threads", "2", "-i", clip, "-an", "-filter_complex", fc, "-map", "[v]"]
    else:
        argv = [*FFMPEG, "-threads", "2", "-i", clip, "-an", "-vf", ",".join(base_vf)]
    if out_frames is not None:
        argv.extend(["-frames:v", str(out_frames)])
    argv.extend([*VIDEO_CODEC, target])
    ctx.run(argv, cwd=target.parent)
    return {
        "path": target.as_posix(),
        "delogo_applied": bool(delogo),
        "expanded_trim_windows": [list(t) for t in expanded_trims],
        "kept_ranges": [list(k) for k in kept],
        "frames": out_frames or max(1, round(sum(e - s for s, e in kept) * SHORT_FPS)),
    }


def short_beats(scenes, cues, lane="verified_case", *, durations=None, director_scenes=None):
    spot_times = [cue["start"] for cue in cues if cue["kind"] == "spot"]
    durs = list(durations) if durations is not None else [float(s.duration_sec) for s in scenes]
    elapsed = 0.0
    frames = list(frame_counts(durs, SHORT_FPS))
    dir_map = {int(item["idx"]): item for item in (director_scenes or [])}
    for index, (scene, dur, count) in enumerate(zip(scenes, durs, frames, strict=True)):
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
            transition = "fadeblack"
        elif index and index % 2 == 0 and not re.search(r"\b(closing|outro)\b", phase):
            transition = "smoothleft" if lane == "original_format" else "fadeblack"
        if not movement and (
            re.search(r"\b(static|still|tableau|establishing|hold)\b", phase)
            or re.search(r"\b(locked[- ]off|static camera|fixed camera|stationary camera)\b", motion)
        ):
            movement = "push"
        punch_at = min(
            (start - elapsed for start in spot_times if elapsed <= start < elapsed + dur),
            default=0.125,
        )
        ds = dir_map.get(getattr(scene, "idx", index + 1), {})
        trim_windows = tuple(
            (float(w[0]), float(w[1])) for w in ds.get("trim_windows", [])
            if len(w) == 2 and float(w[1]) > float(w[0])
        )
        speed = max(0.75, min(1.5, float(ds.get("speed", 1.0))))
        source_start = max(0.0, float(ds.get("source_start", 0.0)))
        bridge_image = str(ds.get("bridge_image", "") or "")
        shake_at = float(ds["shake_at"]) if ds.get("shake_at") is not None else None
        pulse_at = float(ds["pulse_at"]) if ds.get("pulse_at") is not None else None
        hard_cut = bool(ds.get("hard_cut", False))
        if ds.get("transition"):
            transition = normalize_transition(str(ds["transition"]))
        else:
            transition = normalize_transition(transition)
        if ds.get("movement"):
            movement = str(ds["movement"])
        punch_zoom = max(1.0, min(1.16, float(ds.get("punch_zoom", 1.0))))
        yield VisualBeat(
            frames=count, transition=transition, movement=movement, punch_at=punch_at,
            trim_windows=trim_windows, speed=speed, source_start=source_start,
            bridge_image=bridge_image, shake_at=shake_at, pulse_at=pulse_at,
            hard_cut=hard_cut, punch_zoom=punch_zoom,
        )
        elapsed += dur


def _usable_ranges(clip_duration: float, source_start: float, trim_windows: tuple[tuple[float, float], ...]):
    if not trim_windows and source_start <= 0.0:
        return []
    _, kept = sanitize_trim_segments(clip_duration, trim_windows, source_start=source_start, min_segment_sec=1.0)
    return kept


def _short_look(beat: VisualBeat, lane: str) -> list[str]:
    if lane == "original_format":
        grade = "eq=contrast=1.04:saturation=0.99,colorbalance=rs=0.014:bs=-0.012"
    else:
        grade = "eq=contrast=1.06:saturation=0.94,colorbalance=rs=-0.012:bs=0.014"
    filters = [grade, "vignette=angle=PI/7", "noise=alls=3:allf=t+u"]
    if beat.pulse_at is not None:
        pt = max(0.0, beat.pulse_at)
        filters.append(f"eq=brightness='0.11*exp(-8*abs(t-{pt:.3f}))':eval=frame")
    if beat.shake_at is not None:
        st = max(0.0, beat.shake_at)
        win = f"between(t,{st:.3f},{st + 0.45:.3f})"
        filters.append(
            "scale=1124:1998:force_original_aspect_ratio=increase,"
            f"crop=1080:1920:x='22+14*sin(55*t)*if({win},1,0)':y='39+12*cos(47*t)*if({win},1,0)'"
        )
    if beat.movement == "push":
        top = max(0.04, beat.punch_zoom - 1.0)
        zoom = f"1+{top:.3f}*min(on/{max(1, beat.frames - 1)},1)"
    elif beat.movement == "punch":
        start = max(0, min(beat.frames - 2, round(beat.punch_at * SHORT_FPS)))
        amp = max(0.06, beat.punch_zoom - 1.0)
        zoom = f"1+{amp:.3f}*sin(PI*clip((on-{start})/10,0,1))"
    elif beat.punch_zoom > 1.01:
        zoom = f"1+{beat.punch_zoom - 1.0:.3f}*min(on/{max(1, beat.frames - 1)},1)"
    else:
        return filters
    return [
        f"zoompan=z='{zoom}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':"
        f"d=1:s=1080x1920:fps={SHORT_FPS}", *filters,
    ]


def _render_shot(ctx, clip, beat: VisualBeat, fps, work, index, before, after, lane, final):
    stem = work / f"shot-{index:03d}"
    post_filters = []
    if beat.delogo:
        post_filters.append(OMNI_DELOGO_FILTER)
    post_filters.append(FILL_CROP_FILTER)
    if abs(beat.speed - 1.0) >= 0.02:
        post_filters.append(f"setpts=PTS/{beat.speed:.4f}")
    post_filters.extend([f"fps={fps}", "setsar=1", f"tpad=stop_mode=clone:stop={beat.frames}"])
    if lane:
        post_filters.extend(_short_look(beat, lane))
        if final:
            fade = min(round(0.5 * fps), beat.frames // 2)
            if fade > 1:
                post_filters.append(f"fade=t=out:s={beat.frames-fade}:n={fade-1}")
    elif index:
        post_filters.append(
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

    ranges = []
    if beat.trim_windows or beat.source_start > 0.0:
        _, _, clip_dur = probe_video_info(ctx, clip)
        ranges = _usable_ranges(clip_dur, beat.source_start, beat.trim_windows)

    if ranges:
        parts = []
        labels = []
        for ri, (rs, re_) in enumerate(ranges):
            parts.append(f"[0:v]trim=start={rs:.3f}:end={re_:.3f},setpts=PTS-STARTPTS[tr{ri}]")
            labels.append(f"[tr{ri}]")
        if len(labels) > 1:
            fc = ";".join(parts) + f";{''.join(labels)}concat=n={len(labels)}:v=1:a=0[clean];[clean]{','.join(post_filters)}[vout]"
        else:
            fc = parts[0].replace("[tr0]", "[clean]") + f";[clean]{','.join(post_filters)}[vout]"
        ctx.run([
            *FFMPEG, "-threads", "2", "-i", clip, "-an", "-filter_complex_threads", "2",
            "-filter_complex", fc, "-map", "[vout]", "-frames:v", str(beat.frames),
            *VIDEO_CODEC, *segment_args, pattern,
        ], cwd=work)
    else:
        ctx.run([
            *FFMPEG, "-threads", "2", "-i", clip, "-an", "-filter_threads", "2",
            "-vf", ",".join(post_filters), "-frames:v", str(beat.frames), *VIDEO_CODEC,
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
    style = normalize_transition(style)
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
    """Render short transition bridges separately so at most two sources are active."""
    beats = list(beats)
    nominal_half = round(fade_duration * fps / 2)
    boundaries = [0]
    for previous, current in zip(beats, beats[1:]):
        if current.hard_cut:
            boundaries.append(0)
        else:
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


def _master_audio(ctx, mixed, target, work, *, loudness_lra=7):
    loudness = f"loudnorm=I=-16:TP=-1.5:LRA={loudness_lra}"
    ctx.run([
        *FFMPEG, "-i", mixed, "-af", f"{loudness}:print_format=json:stats_file=loudness.json",
        "-f", "null", "-",
    ], cwd=work)
    stats = json.loads((work / "loudness.json").read_text(encoding="utf-8"))
    values = [float(stats[f"input_{key}"]) for key in ("i", "tp", "lra", "thresh")]
    args = []
    if all(map(math.isfinite, values)) and values[0] > -34:
        measured = ":".join(f"measured_{key}={value}" for key, value in zip(
            ("I", "TP", "LRA", "thresh"), values, strict=True,
        ))
        args = ["-af", f"{loudness}:{measured}:offset={float(stats['target_offset'])}:linear=true"]
    ctx.run([*FFMPEG, "-i", mixed, *args, "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s24le", target])


def mix_audio(ctx, narration, durations, duration, cues, target, *, final_fade=True, loudness_lra=7):
    """Loop ambience, place and duck spot effects, then master the combined audio."""
    inputs = ["-i", narration]
    filters = _narration_filters(durations, duration)
    bed_tracks, spot_tracks = [], []
    for index, cue in enumerate(cues, 1):
        is_bed = cue["kind"] == "bed"
        if is_bed:
            inputs += ["-stream_loop", "-1"]
        inputs += ["-i", cue["path"]]
        delay = round(cue["start"] * SAMPLE_RATE)
        filters.append(
            f"[{index}:a]aresample={SAMPLE_RATE},aformat=channel_layouts=stereo,"
            f"volume={cue['gain_db']}dB,adelay={delay}S:all=1,"
            f"apad,atrim=duration={duration:.9f}[cue{index}]"
        )
        (bed_tracks if is_bed else spot_tracks).append(f"[cue{index}]")
    if bed_tracks and spot_tracks:
        # Duck continuous ambience beneath speech while keeping short impact spots punchy.
        filters += [
            f"{''.join(bed_tracks)}amix=inputs={len(bed_tracks)}:duration=first:normalize=0[beds]",
            f"{''.join(spot_tracks)}amix=inputs={len(spot_tracks)}:duration=first:normalize=0[spots]",
            "[voice]asplit=2[dry][key]",
            "[beds][key]sidechaincompress=threshold=0.055:ratio=3:attack=12:release=180[ducked]",
            "[dry][ducked][spots]amix=inputs=3:duration=first:normalize=0,alimiter=limit=0.92",
        ]
    elif bed_tracks:
        filters += [
            f"{''.join(bed_tracks)}amix=inputs={len(bed_tracks)}:duration=first:normalize=0[effects]",
            "[voice]asplit=2[dry][key]",
            "[effects][key]sidechaincompress=threshold=0.055:ratio=3:attack=12:release=180[ducked]",
            "[dry][ducked]amix=inputs=2:duration=first:normalize=0",
        ]
    else:
        filters += [
            f"{''.join(spot_tracks)}amix=inputs={len(spot_tracks)}:duration=first:normalize=0[spots]",
            "[voice][spots]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.92",
        ]
    fade = min(0.5, duration / 2, durations[-1] / 2)
    output = filters.pop()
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
        _master_audio(ctx, mixed, target, work, loudness_lra=loudness_lra)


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

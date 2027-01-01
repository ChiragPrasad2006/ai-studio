"""Voice reference validation, TTS year pronunciation, and narration mastering."""

import json
import math
import re
import string
import subprocess
import tempfile
import wave
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parents[1]
ANCHOR_WAV = STUDIO_ROOT / "assets/alder_wick_voice.wav"
ANCHOR_TXT = ANCHOR_WAV.with_suffix(".txt")
BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
CUSTOM_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
MISSING_ANCHOR_WARNING = "Voice anchor WAV is missing. Using Qwen3-TTS 1.7B-CustomVoice."
TEMPERATURE = 0.6
FINAL_TAIL_SEC = 0.5
OMNI_SCENE_SEC = 10
MAX_TEMPO = 1.25
LOUDNORM = "loudnorm=I=-16:TP=-1.5:LRA=11"
YEAR = re.compile(r"(?<![\w.,])[12]\d{3}(?!\w|[.,]\d)")
SMALL = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen",
)
TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def validate_anchor(audio, transcript):
    """Validate a local PCM reference and its nonempty, verbatim transcript."""
    if audio.is_symlink() or not audio.is_file():
        raise ValueError("Voice anchor must be a readable, regular WAV file")
    if not transcript.strip():
        raise ValueError("Voice anchor requires its exact spoken transcript")
    with wave.open(str(audio), "rb") as stream:
        frames = stream.getnframes()
        duration = frames / stream.getframerate()
        if not 8 <= duration <= 12:
            raise ValueError(f"Voice anchor must be 8–12 seconds (got {duration:.2f}s)")
        pcm = stream.readframes(frames)
        if len(pcm) != frames * stream.getsampwidth() * stream.getnchannels():
            raise ValueError("Voice anchor WAV is truncated")
        if stream.getsampwidth() == 1:
            pcm = pcm.replace(b"\x80", b"\x00")
        if not any(pcm):
            raise ValueError("Voice anchor WAV contains no audible data")
    return duration


def voice_reference(mode, ref_audio=None, ref_text=None):
    """Load the default reference once and report the sole automatic voice fallback."""
    if mode == "custom":
        return CUSTOM_MODEL, None, None, None
    if mode != "clone":
        raise ValueError("Unsupported Qwen3-TTS voice mode")
    if ref_audio is not None:
        if not Path(ref_audio).is_file() or not (ref_text or "").strip():
            raise ValueError("An explicit clone reference requires a local WAV and transcript")
        return BASE_MODEL, str(ref_audio), ref_text, None
    if not ANCHOR_WAV.exists() and not ANCHOR_WAV.is_symlink():
        return CUSTOM_MODEL, None, None, MISSING_ANCHOR_WARNING
    if ANCHOR_TXT.is_symlink() or not ANCHOR_TXT.is_file():
        raise ValueError("Voice anchor WAV exists but its local transcript is missing or invalid")
    transcript = ANCHOR_TXT.read_text(encoding="utf-8-sig").strip()
    validate_anchor(ANCHOR_WAV, transcript)
    return BASE_MODEL, str(ANCHOR_WAV), transcript, None


def _under_hundred(value):
    if value < 20:
        return SMALL[value]
    tens, ones = divmod(value, 10)
    return TENS[tens] + ("-" + SMALL[ones] if ones else "")


def _spoken_year(digits):
    century, year = divmod(int(digits), 100)
    if century in {10, 20} and year < 10:
        thousands = "one thousand" if century == 10 else "two thousand"
        return thousands + (" " + SMALL[year] if year else "")
    if not year:
        return _under_hundred(century) + " hundred"
    if year < 10:
        return _under_hundred(century) + " oh " + SMALL[year]
    return _under_hundred(century) + " " + _under_hundred(year)


def pronounce_years(text):
    return YEAR.sub(lambda match: _spoken_year(match[0]), text)


def caption_years(initial_prompt):
    """Match year pronunciations that actually occur in the unmodified script."""
    years = dict.fromkeys(YEAR.findall(initial_prompt or ""))
    patterns = []
    for digits in years:
        words = re.split(r"[- ]+", _spoken_year(digits))
        if len(words) == 3 and words[1] == "thousand":
            phrase = r"[- ]+".join(words[:2]) + r"(?: and)?[- ]+" + words[-1]
        else:
            phrase = r"[- ]+".join(words)
        patterns.append((re.compile(r"\b" + phrase + r"\b", re.I), digits))
    return sorted(patterns, key=lambda pattern: -len(pattern[0].pattern))


def restore_caption_years(words, patterns):
    """Collapse a spelled-out year while retaining its first and last word timestamps."""
    if not patterns or not words:
        return words
    result = []
    i = 0
    while i < len(words):
        word = words[i]
        for end in range(min(i + 4, len(words)), i, -1):
            phrase = " ".join(item["word"] for item in words[i:end])
            converted = phrase
            for pattern, digits in patterns:
                if pattern.fullmatch(phrase.strip(string.punctuation + " “…”‘’")):
                    converted = pattern.sub(digits, phrase, count=1)
                    break
            if converted != phrase:
                result.append({
                    **word,
                    "word": converted,
                    "end": words[end - 1]["end"],
                    "probability": min(item["probability"] for item in words[i:end]),
                })
                i = end
                break
        else:
            result.append(word)
            i += 1
    return result


def _ffmpeg(source, filters, rate, destination=None, loglevel="error"):
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", loglevel, "-y",
        "-i", str(source), "-af", filters, "-ac", "1", "-ar", str(rate),
    ]
    if destination is None:
        command.extend(("-f", "null", "-"))
    else:
        command.extend(("-c:a", "pcm_s16le", str(destination)))
    output = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if output.returncode:
        raise RuntimeError(f"FFmpeg narration processing failed: {output.stderr.strip()[-1200:]}")
    return output.stderr


def trim_speech(path, rate):
    """Trim both edges only and retain a short margin before and after speech."""
    trim = (
        "silenceremove=start_periods=1:start_duration=0.02:"
        "start_threshold=-50dB:start_silence=0.055"
    )
    trimmed = path.with_suffix(".trimmed.wav")
    _ffmpeg(path, f"{trim},areverse,{trim},areverse", rate, trimmed)
    with wave.open(str(trimmed), "rb") as stream:
        if stream.getnframes() == 0:
            raise ValueError("TTS returned no audible speech")
    trimmed.replace(path)


def _wav_length(path):
    with wave.open(str(path), "rb") as stream:
        return stream.getnframes(), stream.getframerate()


def _loudnorm(source, destination, rate, analysis_frames):
    filters = [
        "afade=t=in:d=0.008",
        "areverse", "afade=t=in:d=0.008", "areverse",
        f"apad=whole_len={analysis_frames}",
    ]
    first_pass = _ffmpeg(
        source, ",".join([*filters, f"{LOUDNORM}:print_format=json"]), rate, loglevel="info"
    )
    stats = re.search(r'\{\s*"input_i".*?\}', first_pass, re.S)
    if stats is None:
        raise ValueError("FFmpeg did not report narration loudness")
    values = json.loads(stats[0])
    measurements = {
        "measured_I": values["input_i"],
        "measured_TP": values["input_tp"],
        "measured_LRA": values["input_lra"],
        "measured_thresh": values["input_thresh"],
        "offset": values["target_offset"],
    }
    if any(not math.isfinite(float(value)) for value in measurements.values()):
        raise ValueError("Narration scene has no measurable speech")
    second_pass = ":".join([LOUDNORM, *(f"{key}={val}" for key, val in measurements.items())])
    _ffmpeg(source, ",".join([*filters, second_pass]), rate, destination)


def polish_scene(source, destination, *, final=False, slot_seconds=None):
    """Master scene speech, preserve its words, and write exact PCM tail/slot padding."""
    frames, rate = _wav_length(source)
    tail = round(FINAL_TAIL_SEC * rate) if final else 0
    slot = round(slot_seconds * rate) if slot_seconds is not None else None
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        work = Path(tmp)
        if slot is not None and frames + tail > slot:
            # Leave a short timing cushion for the tempo filter's block rounding.
            fit = slot - tail - round(0.04 * rate)
            if fit <= 0 or frames / fit > MAX_TEMPO:
                raise ValueError(f"Narration does not fit the {slot_seconds}s scene slot")
            fitted = work / "fitted.wav"
            _ffmpeg(source, f"atempo={frames / fit:.8f}", rate, fitted)
            source = fitted
            frames, _ = _wav_length(source)
        scene_frames = slot if slot is not None else frames + tail
        if frames + tail > scene_frames:
            raise ValueError("Mastered narration exceeded its scene slot")
        normalized = work / "normalized.wav"
        _loudnorm(source, normalized, rate, max(scene_frames, round(0.4 * rate)))
        with wave.open(str(normalized), "rb") as stream:
            pcm = stream.readframes(frames)
        if len(pcm) != frames * 2:
            raise ValueError("Mastered narration lost audio frames")
        with wave.open(str(destination), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            stream.writeframes(pcm + bytes(2 * (scene_frames - frames)))

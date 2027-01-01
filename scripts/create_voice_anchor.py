"""Create the one-time Alder Wick voice reference, or validate an existing pair."""

import argparse
import os
import shutil
import sys
import tempfile
import wave
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workers.voice_audio import ANCHOR_TXT, ANCHOR_WAV, _ffmpeg, trim_speech, validate_anchor

TRANSCRIPT = (
    "By dusk, the rain had washed every footprint from the alley. "
    "I left the lamp burning. Some things come back when they know you're waiting."
)
DELIVERY = (
    "A restrained, deadpan noir narrator. Low, steady register, conversational pace, "
    "quiet authority and crisp consonants. Close, dry recording with the last word fully spoken."
)


def generate_reference(work):
    from pipeline.gpu_mutex import standalone_gpu
    from workers.tts_worker import _synthesize_qwen3

    with standalone_gpu():
        result = _synthesize_qwen3(
            [{"shot_index": 0, "text": TRANSCRIPT, "instruct": DELIVERY}],
            work, work, "custom", "Ryan", None, None,
        )
    path = Path(result["beats"][0]["wav_path"])
    with wave.open(str(path), "rb") as source:
        rate = source.getframerate()
    trim_speech(path, rate)
    with wave.open(str(path), "rb") as source:
        duration = source.getnframes() / rate
    if not 8 <= duration <= 12:
        target = 8.2 if duration < 8 else 11.8
        ratio = duration / target
        if not 0.8 <= ratio <= 1.25:
            raise ValueError(f"Generated reference is {duration:.2f}s. Provide an 8–12s take.")
        fitted = work / "fitted.wav"
        _ffmpeg(path, f"atempo={ratio:.8f}", rate, fitted)
        path = fitted
    return path, TRANSCRIPT


def lock_reference(wav=None, transcript=None):
    if ANCHOR_WAV.exists() or ANCHOR_WAV.is_symlink():
        if wav is not None:
            raise FileExistsError("Alder Wick WAV is already locked")
        if ANCHOR_TXT.is_symlink() or not ANCHOR_TXT.is_file():
            raise ValueError("Existing Alder Wick WAV requires its local transcript")
        return validate_anchor(ANCHOR_WAV, ANCHOR_TXT.read_text(encoding="utf-8-sig"))

    with tempfile.TemporaryDirectory(dir=ANCHOR_WAV.parent) as tmp:
        work = Path(tmp)
        if wav is None:
            source, text = generate_reference(work)
        else:
            source = wav
            text = transcript.read_text(encoding="utf-8-sig").strip()
        duration = validate_anchor(source, text)
        pending_wav = work / "anchor.wav"
        pending_text = work / "anchor.txt"
        shutil.copyfile(source, pending_wav)
        pending_text.write_text(text + "\n", encoding="utf-8")
        if ANCHOR_TXT.is_symlink():
            raise ValueError("Existing Alder Wick transcript must be a regular file")
        if ANCHOR_TXT.exists():
            if ANCHOR_TXT.read_text(encoding="utf-8-sig").strip() != text:
                raise FileExistsError("Existing Alder Wick transcript differs from this take")
        else:
            os.link(pending_text, ANCHOR_TXT)
        # Hard-link the WAV last. An existing anchor wins if another run races this one.
        os.link(pending_wav, ANCHOR_WAV)
    return duration


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, help="Authorized 8–12 second PCM WAV")
    parser.add_argument("--transcript", type=Path, help="UTF-8 file with exactly the spoken words")
    args = parser.parse_args(argv)
    if (args.wav is None) != (args.transcript is None):
        parser.error("--wav and --transcript must be provided together")
    try:
        duration = lock_reference(args.wav, args.transcript)
    except (OSError, ValueError, RuntimeError, wave.Error) as exc:
        parser.exit(1, f"Voice anchor error: {exc}\n")
    print(f"Voice anchor locked ({duration:.2f}s) at {ANCHOR_WAV} and {ANCHOR_TXT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

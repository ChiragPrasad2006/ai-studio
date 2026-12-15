# ai-studio
Local-first, VRAM-safe automated AI short-film production pipeline

## Local runtime

This project targets Windows and keeps runtime paths relative to the repository
root. Configure the Python environment in `.venv` and a separate ComfyUI checkout
in `ComfyUI/`; both are local-only and are not included in Git. Keep model
weights and caches under `.cache/`, and generated episode assets under
`episodes/<episode-id>/` or `exports/`.

Set `GEMINI_API_KEY` in the environment or a local `.env` file when using cloud
keyframe generation. Never commit credentials, model files, rendered media, or
local environments.

## Validation

`test_pipeline.py` is a manual end-to-end smoke script, not a pytest suite. It
requires the local GPU/model stack and FFmpeg; faster-whisper may fetch its model
if it is not already cached. Run it only when those prerequisites are installed
and downloading a missing model is acceptable.

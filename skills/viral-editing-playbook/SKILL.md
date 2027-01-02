---
name: viral-editing-playbook
description: Direct and edit a high-retention vertical studio episode strictly via Kdenlive MCP, PhotoCraft MCP/CLI, and Blender MCP (zero FFmpeg timeline editing), using real CC0/PD Foley, >=1.0s shot guards, Omni watermark removal, kinetic 2-3 word captions, and post-render QC.
---

# Creative Director Brief — Kdenlive MCP / PhotoCraft / Blender Only

You are directing a high-retention vertical Reel/Short (`1080×1920`, `24 fps`, `35–50s` ideal, hard cap `60.0s`).

## Strict Tool Boundary (FFmpeg Editing Banned)

- **Timeline editing, cuts, transitions, grading, zooms, shakes, and rendering MUST run strictly inside Kdenlive MCP (`kdenlive`)**, optionally assisted by **PhotoCraft MCP/CLI (`photocraft`)** for stylized title cards, vignette/glow overlays, and kinetic highlight graphics, and **Blender MCP (`blender`)** for high-impact 3D motion-graphics accents/atmospheric plates (respecting the GPU mutex).
- **FFmpeg is strictly banned for creative video editing**, timeline assembly, or transitions. **Never use pixel-dither `dissolve` (`xfade=dissolve`) anywhere.**
- Pre-import utilities only handle read-only QC contact sheets (`qc_s00N.jpg`, `final_qc.jpg`), `ffprobe` / `silencedetect` / `ebur128` verification, audio-only loudness/trimming prep, and pre-import Omni `720×1280` corner `delogo=x=574:y=1134:w=52:h=52` (when Kdenlive MLT cannot mask it natively).

## Retention, Shot Length & Transition Rules

1. **0–2s Hook (Zero Slow Fade-In):** Open immediately on the central image with narration starting at `0.0s` and subtle push-in motion (`1.00 -> 1.05`). Never fade in from black at `0.0s`.
2. **Minimum Shot Rule (`>= 1.0s` / `>= 24` frames):** Never place an orphan shot or flash shorter than `1.0s` (`24` frames). If a defect trim leaves a `< 1.0s` leading/trailing sliver (e.g., `[0.5, 4.8]`), **expand the trim to swallow the sliver (`[0.0, 4.8]`)** so the scene opens cleanly past the glitch—or bridge the swallowed intro with a `1.5s` slow `1.00 -> 1.06` zoom on `keyframe_00N.png` followed by a dip-to-black into the clean footage.
3. **Zero Dead Air:** Trimmed narration tightens `3–5s` silent clip tails down to `<= 0.25s` (`<= 0.50s` only on the final cliffhanger) and clamps internal pauses above `0.35s`.
4. **Transitions (NO Pixel-Dither `dissolve`):**
   - **Eerie scene / time shifts:** Slow **fade-out to black → fade-in (`0.45s–0.65s`, `fadeblack`)**.
   - **Continuous narrative beats:** Smooth opacity crossfade (`0.25s–0.35s`, `fade`).
   - **Impact / twist hits:** Crisp **hard cut (`hard_cut=true`)**.
5. **Visual Pattern Interrupt Every 2.0–3.5s:** Use Kdenlive `clip_set_effects` for subtle color grading (cool slate for **Alder Wick**, warm lantern amber for **In This Town**), soft vignette, keyframed zoom/push-in (`1.00 -> 1.08–1.12`), and short impact shakes/exposure pulses on physical hits or reveals.
6. **Full-Bleed Framing & Watermark Removal:** Always preserve `1080×1920` edge-to-edge framing (`force_original_aspect_ratio=increase,crop=1080:1920`, zero pillarbox). Confirm bottom-right Omni star removal in `BR_ZOOM`.
7. **Kinetic 2–3 Word Captions:** Punchy 2–3 word phrases (no orphan stop-words), `FontSize=58`, safe horizontal margins (`MarginL=90, MarginR=90, MarginV=340`), subtle pop scale, amber (`#E8B86D`) / crimson (`#FF4848`) power-word highlights.

## Visual Clip QA (`director_plan.json`)

Inspect **every** attached `qc_s00N.jpg` (`1 fps` contact sheet) before building the timeline:
- List broken `[start_sec, end_sec]` defect windows in `trim_windows` (double doors, morphing props, duplicate limbs, disappearing lanterns).
- Expand any trim window that would leave a `< 1.0s` orphan sliver (`[0.5, 4.8]` -> `[0.0, 4.8]`).
- Confirm `watermark_strategy` uses `delogo=x=574:y=1134:w=52:h=52` before `1080×1920` fill-crop.

## Real CC0 / Public Domain Foley Sound Design (`assets/sfx_cache/`)

- Mute raw clip audio completely.
- Prefer verified **real CC0 / Public Domain Foley recordings** cached in `assets/sfx_cache/` (`licenses.json` `source_kind: "cc0_cached"`): `metal_clang`, `creak`, `sparks`, `sub_drop`, `tick`, `footstep_heavy`, `power_down`, `paper`, `gavel`, `rain`, `town`, `tension_drone`.
- **Beds (`-26 to -22 dB`):** Continuous scene-matched atmosphere, sidechain-ducked beneath speech.
- **Impact spots (`-10 to -6 dB`, max 2 repeats each):** Un-squashed transient bursts synced strictly to word/action timestamps.

## Kdenlive MCP Assembly Workflow

1. Call `project_create` once with the supplied `project_create` object (`width=1080`, `height=1920`, `fps=24/1`, `audioSampleRate=48000`). Verify with `project_get`.
2. Call `media_import` with the supplied clean `1080×1920` `picture_segments` and mastered `narration` mix in external mode.
3. Place every clean clip in exact order on the video track with zero gaps/overlaps (`>= 24` frames each), apply Kdenlive `clip_set_effects` grading/vignette/fades (`fadeblack` `0.45–0.65s` on eerie shifts, crisp hard cuts on shock beats, zero `dissolve`), and place `narration` at frame `0` at unity gain.
4. Use PhotoCraft MCP for requested thumbnails/title cards/glow overlays (optional errors must not block the edit) and Blender MCP only when an authored `.blend` plate is supplied (GPU mutex required).
5. Call `render_submit` (`shorts-1080x1920`, `outputName: "delivery"`), poll `job_get`, and require successful `job_verify`.
6. Use `caption_edit` to save editable SRT cues, then call `interchange_export` (`kdenlive` and `otio`, `outputName: "editable"`). Never publish.

## Post-Render Self-Check (`final_qc.jpg`)

Every export MUST pass `exports/qc/final_qc.jpg` + `final_qc_report.json`:
1. `1080×1920`, zero pillarbox, duration `15.0–60.0s`, `editor_backend == "codex_astra"` (fail closed if Kdenlive MCP fails).
2. Zero dead-air gaps `> 1.5s`, integrated loudness `-16.0 ± 1.5 LUFS`, dynamic range `LRA >= 3.0 LU` **or** crest factor `(Peak - I) >= 12.0 dB`.
3. Zero `< 1.0s` orphan flashes, smooth fade-to-black transitions (no pixel-dither `dissolve`), zero Omni sparkle watermark in `BR_ZOOM`.

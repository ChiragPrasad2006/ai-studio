---
name: omni-video-cookbook
description: Produce one original-format scene at a time with the studio's supervised Gemini Videos (Omni) driver.
---

# In This Town video

Plan five or six scenes at roughly 10 seconds each for a 50–60 second Instagram Reel. Give each shot its own keyframe and motion direction. The final shot can resolve the story or end at a clear cliffhanger.

## Live-verified Gemini Desktop selectors (`D:\ai-studio\config\omni_ui.json`)

Verified on `Gemini` (`app-1.29.3`, `https://gemini.google.com/videos` and `New chat -> Upload and tools -> Create video`) via `windows-mcp==0.9.1` with `WINDOWS_MCP_MAX_TREE_ELEMENTS="4000"`:

- **Window:** `Gemini` (launched via `launch_gemini()`, closed cleanly including tray/helper processes via `close_gemini()` after `VIDEO_DONE`)
- **Sidebar entry (optional gallery view):**
  - If sidebar is collapsed: `button "Open sidebar"`
  - Expanded sidebar (`region "Side navigation"` → `navigation "Additional actions menu"`): `button "More options"` `(144,272)` → flyout `menu item "Videos"` `(404,282)` (navigates to `https://gemini.google.com/videos`)
- **Fresh stateless scene entry (preferred per scene):**
  - `link "New chat"` `(144,112)` (if `button "Deselect Images"` is active, click it first)
  - `button "Upload and tools"` → `menu item checkbox "Create video"`
  - Active Videos-mode pill: `button "Deselect Videos"`
- **Mandatory format setup BEFORE pasting or submitting:**
  - **Aspect ratio:** `button "Aspect ratio, Landscape (16:9)"` (default on fresh `Create video`!) → click → `menu item radio button "Portrait (9:16)"` → verify `button "Aspect ratio, Portrait (9:16)"`
  - **Format (present on `/videos` gallery view):** `button "Format, Video"` → `menu item radio button "Video"` (never `"GIF"`)
  - **Model picker:** `button "Open mode picker, currently ..."` (`Neon High` / `Helium High` / `Carbon`)
- **Composer & keyframe attachment:**
  - Composer: `edit "Enter a prompt for Gemini"` (`[value:"Describe your video"]` when blank)
  - Attachment: standard Windows `CF_HDROP` `Ctrl+V` paste of `assets/keyframe_00N.png` while focused in the composer (stays in `Videos` mode when `Deselect Videos` is already active; Gemini does **not** expose the filename in the UIA tree)
  - Attachment read-back: `button "Remove attachment"` (count `0` before paste, `1` after paste)
- **Submit, progress & download:**
  - Submit button: `button "Send message"`
  - In-progress indicator: `"Stop response"` (or `"Stop generating"`)
  - Download button: `button "Download video"` (or `button "Download"`, probed/confirmed live during first video turn; saved directly to `%USERPROFILE%\Downloads`)
  - Note: A standalone `Save as` / `Open file` dialog remains blocked by `supervised_ui.py` `BLOCKED` rules.

```json
{
  "window": "Gemini",
  "mode": "Deselect Videos",
  "new_scene": "New chat",
  "sidebar_expand": "Open sidebar",
  "tools_button": "Upload and tools",
  "create_video_item": "Create video",
  "deselect_images": "Deselect Images",
  "aspect_ratio_prefix": "Aspect ratio,",
  "aspect_ratio_portrait": "Portrait (9:16)",
  "format_prefix": "Format,",
  "format_video": "Video",
  "composer": "Enter a prompt for Gemini",
  "attachment": "Remove attachment",
  "generate": "Send message",
  "generating": "Stop response",
  "download": "Download video",
  "retryable": "having a hard time fulfilling your request"
}
```

## One scene per session

1. **Reset & select Videos mode.** Open a fresh supervised desktop connection to `Gemini`. Start `New chat`, confirm no leftover `Remove attachment` or active generation, clear `Deselect Images` if active, and turn on `Upload and tools` → `Create video` until `Deselect Videos` appears.
2. **Lock video format BEFORE attaching.** If `Format, ...` is present and not `Format, Video`, select `Video`. If `Aspect ratio, ...` is present and not `Aspect ratio, Portrait (9:16)`, select `Portrait (9:16)`. Verify `Portrait (9:16)` (and `Format, Video` when present).
3. **Attach the keyframe.** Put the active episode's `assets/keyframe_00N.png` on the clipboard as `CF_HDROP`, paste (`Ctrl+V`) into the verified blank composer, and require exactly one `Remove attachment` button while `Deselect Videos` and `Portrait (9:16)` stay active.
4. **Submit the shot.** Enter the current scene's `motion_prompt`, verify composer read-back and attachment, write the submission receipt into `omni_state.json` before clicking `Send message` so an interrupted click cannot be replayed on resume, and wait up to 4 minutes for completion.
5. **Download, validate & clean up.** Allow up to 1 minute for one new MP4 in `%USERPROFILE%\Downloads`. Verify `ftyp` header, `ffprobe` video stream, portrait orientation, and duration (`4–12s`), retime silently to measured narration length, save to `clips/s00N.mp4`, update `omni_state.json` atomically, and call `close_gemini()` once `VIDEO_DONE` finishes (before Stage 5 Kdenlive/PhotoCraft).

The driver allows one retry for a verified transient error before submission. A daily video quota, missing or changed selector, blocked prompt, unconfirmed submission, timeout, or invalid download hands only unfinished scenes to Wan 2.2. Operator stop and the production deadline end the run.

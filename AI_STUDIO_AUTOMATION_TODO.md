# Stage 5 editor migration

Kdenlive MCP is the primary Stage 5 editor. Astra creates a vertical project, builds the picture and narration tracks, grades when supported, verifies a clean Melt render, and exports editable captions in Kdenlive and OTIO. The runner applies the studio caption style to the delivery MP4 and verifies its streams and duration. If Kdenlive fails within the nightly window, the supervised FFmpeg assembler uses the same measured scene boundaries, narration and captions. Each run records its editor and any fallback in `edit-result.json`.

The global MCP registrations use the studio root. The isolated Stage 5 Astra process narrows Kdenlive and PhotoCraft to that episode. PhotoCraft runs headless and handles the first-keyframe thumbnail when present. For operator-authored 3D or lighting shots, Astra uses a restricted Blender MCP pass with a fixed render operation. It requests a still plate from `assets/sNNN-composite.blend` and closes Blender before Melt starts. GPU checks and the existing deadline and approval flow remain in force.

## Installed tools

| Tool | Installed path or runtime |
|---|---|
| Kdenlive 26.12.0 | `C:\Users\Kmai1\AppData\Local\Programs\Kdenlive\bin\kdenlive.exe` |
| Kdenlive MCP 1.4.0 | `D:\kdenlive-mcp-install\kdenlive-mcp-1.4.0-windows-x64\kdenlive-mcp.cmd` |
| Bundled Melt 7.43.0 | `D:\kdenlive-mcp-install\kdenlive-mcp-1.4.0-windows-x64\runtime\bin\melt.exe` |
| Bundled FFmpeg and FFprobe | Same runtime bin directory. Kdenlive doctor verified both and the required MLT services and encoders. |
| PhotoCraft CLI 0.25.0 | `D:\photocraft-bin-0.25.0\photocraft-cli.exe` from the checksum-verified Windows x64 portable release. GNU Rust 1.101 was detected after toolchain installation. PhotoCraft did not need a source build. |
| Blender 5.3.1 | `D:\Blender\blender.exe`. The existing Codex MCP uses `uvx mcp-for-blender`. The stage uses a hash-pinned protocol-23 add-on staged inside the studio workspace. |

[Kdenlive MCP upstream](https://github.com/AMMIROSOH/Kdenlive-mcp/tree/9fb8ae212519df32a48e6c3aebc76f3dcf81fae4) · [PhotoCraft 0.25.0 release](https://github.com/storytold/photocraft/releases/tag/v0.25.0)

## Exact Codex entries

The existing Blender entry is reproduced below for reference. Kdenlive uses the absolute Node launcher so Codex does not depend on shell batch-file resolution. The configuration was backed up to `C:\Users\Kmai1\.codex\config.toml.before-studio-edit-20270101-005704`.

```toml
[mcp_servers.kdenlive]
command = 'C:\Program Files\nodejs\node.exe'
args = ['D:\kdenlive-mcp-install\kdenlive-mcp-1.4.0-windows-x64\app\dist\cli.js', '--root', 'D:\ai-studio', '--client-id', 'codex-astra']
startup_timeout_sec = 30
tool_timeout_sec = 300

[mcp_servers.photocraft]
command = 'D:\photocraft-bin-0.25.0\photocraft-cli.exe'
args = ['mcp', '--headless', '--automation-read-root', 'D:\ai-studio', '--automation-write-root', 'D:\ai-studio']
startup_timeout_sec = 20
tool_timeout_sec = 120

[mcp_servers.blender]
command = "uvx"
args = ["mcp-for-blender"]
```

## Stage 5 verification

### Installed and live checks

- `kdenlive-mcp --doctor` returned exit 0 with Melt 7.43.0, FFmpeg and FFprobe, the required MLT services and the H.264 and AAC encoders. Kdenlive 26.12.0 is installed through WinGet.
- `codex mcp get kdenlive`, `codex mcp get photocraft`, and `codex mcp get blender` all resolved. The original Resolve and Blender Codex entries were preserved.
- PhotoCraft CLI version 0.25.0 reported success. The native headless MCP handshake and compact `command_list` succeeded. The [direct CLI thumbnail](episodes/media_stage_smoke_0101/exports/thumbnail.png) and [Astra thumbnail](episodes/media_stage_smoke_0101/exports/kdenlive-1798746171809602200/thumbnail.jpg) are both 540×960.
- The [Astra render](episodes/media_stage_smoke_0101/exports/kdenlive-1798746171809602200/final.mp4) is a 1080×1920 H.264/AAC MP4 that runs 1.877 seconds. [Kdenlive project](episodes/media_stage_smoke_0101/exports/kdenlive-1798746171809602200/project/artifacts/editable.kdenlive) · [OTIO timeline](episodes/media_stage_smoke_0101/exports/kdenlive-1798746171809602200/project/artifacts/editable.otio)
- Astra connected to Blender MCP and produced a [270×480 composited still](episodes/blender-stage5-smoke/exports/plate-001.png) on the owned Blender session. The installed add-on refuses background mode. The supervised bridge uses the compatible staged add-on in an owned GUI and rechecks the GPU before Melt. The original interactive Blender add-on copy was preserved.
- A simulated editor timeout reached real FFmpeg and produced a [16-second 1080×1920 H.264/AAC export](episodes/stage5-fallback-smoke/exports/stage5-fallback-smoke_short.mp4). A normal dry run reached `AWAIT_APPROVAL`. The short media fixture intentionally bypasses the delivery minimum only in smoke mode.

### Antigravity addendum

`C:\Users\Kmai1\AppData\Local\agy\bin\agy.exe` reported version 1.6.7, a signed-in account, and `gemini-helium-high` and `gemini-helium-xhigh` from its model list. Stage 5 looks up the model again before each retry. It uses High unless the operator sets `stage5_fallback_effort` to `xhigh` and the remaining deadline is at least 45 minutes. It reserves 120 seconds for FFmpeg and requires both JSON success and valid edit artifacts.

Added studio-scoped Kdenlive and PhotoCraft entries to `~/.gemini/config/mcp_config.json`, with tool allowlists. The Blender mirror is disabled by default. The isolated retry disallows direct file and shell actions and other registered MCP tools. Config backups are `mcp_config.json.before-studio-20270101-011621` and `settings.json.before-studio-20270101-011621` in their respective directories. Other server entries were preserved. See [Google's MCP configuration](https://antigravity.google/docs/mcp/) and [Antigravity headless output and timeout behavior](https://antigravity.google/docs/cli/headless/).

Injected a nonzero Codex exit with a 429 diagnostic and ran the real Helium recovery. It produced the [1.877-second H.264/AAC video](episodes/media_stage_smoke_0101/exports/media_stage_smoke_0101_short.mp4), the [24 fps 1080×1920 Kdenlive project](episodes/media_stage_smoke_0101/exports/kdenlive-1798746677345268100/project/artifacts/editable.kdenlive), [OTIO](episodes/media_stage_smoke_0101/exports/kdenlive-1798746677345268100/project/artifacts/editable.otio), and a [PhotoCraft thumbnail](episodes/media_stage_smoke_0101/exports/kdenlive-1798746677345268100/thumbnail.jpg). The receipt recorded `antigravity_helium`; Nightly runs also persist the editor in `episode.json`. A preview inspection confirmed framing and caption readability. An earlier retry had produced a landscape timeline inside a vertical container. The editor now supplies exact portrait project settings and validates the canonical timeline before accepting the export.

### Test commands

```text
Automation-Agent
D:\MLops\.venv\Scripts\ruff.exe check backend/ desktop_controller/ tests/ scripts/ --select F,E9
All checks passed!
D:\MLops\.venv\Scripts\python.exe -m pytest tests/ -q
607 passed in 342.36s (0:05:42)

ai-studio
D:\MLops\.venv\Scripts\ruff.exe check pipeline tests scripts/episode_gate.py scripts/register_nightly_job.py --select F,E9
All checks passed!
.\.venv\Scripts\python.exe -m pytest tests -q
54 passed, 1 warning in 2.74s
.\.venv\Scripts\python.exe -m pipeline.runner --run-nightly --deadline-ist 07:00 --dry-run
dry-f29151f915b1 AWAIT_APPROVAL D:\ai-studio\episodes\dry-f29151f915b1\episode.json
```

The warning comes from the existing pydub/audioop deprecation. The routing cases cover Astra success, timeout, nonquota failure, 429 into Helium success, and 429 plus Helium failure into FFmpeg. The paused nightly job `job_8e72e605dabf` was re-pinned to `studio-nightly-v1:63f7b1b9cfeac621ac7fbd6d6d780df8bb77f06eeb7f22769afbcea2963cbde0` without dispatching a job. Both repositories remain uncommitted. This editor work did not exercise social upload or the full live research, Gemini and Discord workflow.

### Stage 5 changed files

- ai-studio's `pipeline/stages/stage_codex_resolve.py`, `pipeline/stages/agy_editor.py`, `pipeline/stages/blender_composite.py`, `pipeline/runner.py`, `pipeline/gpu_mutex.py`, `pipeline/runtime.py`, `pipeline/schemas.py`, and `tests/test_pipeline_state_machine.py`.
- ai-studio's `.gitignore`, `skills/viral-editing-playbook/SKILL.md`, `AUTOMATION_RUNBOOK.md`, and this verification report.
- Automation-Agent's `config/mcp_servers.yaml` with disabled Kdenlive and PhotoCraft templates.

## Previous nightly implementation and verification

### Original commissioning record

Checked 1 January 2027 IST. The implementation and offline rehearsal are complete. Live commissioning is pending. Keep the job paused until the [operator preflight](AUTOMATION_RUNBOOK.md) succeeds. Changes are uncommitted in all three repositories because live checks remain open. No social content was uploaded.

## Status

- [x] Identify studio entry points, environments, CLI options, model files and resource constraints.
- [x] Add loopback unload, staged execution, deadline handling, exclusive GPU handoff, hash-checked resume, emergency-stop checks, Discord review storage and an approval-gated publisher.
- [x] Register paused job `job_8e72e605dabf` twice with the same result through the in-process Automation-Agent API and its configured SQLite database. The schedule is `30 20 * * *` UTC, 02:00 IST. The job has a 300-minute timeout, a 07:00 IST cutoff, a 1,500-minute expected interval, no memory and no worktree. Only file reads, file writes, command execution and desktop control are granted.
- [x] Check the fixed dispatch and source pins with the real isolated gate and a simulated production child. Gate SHA-256 is `98aba3dade4b430844d779dbd6b7f6a65c22e3eee23a3d9daddf121a4fd5c7b6`. Probe returned `{"action":"start_or_resume","episode_id":"short-2027-01-01"}`. The scheduler did not dispatch a live episode.
- [x] Verify dry run, resume, cutoff, review refusal, disk and VRAM gates, and offline adapters. Verify real audio, captions and image-to-video inference separately.
- [x] Switch both EvidenceLens search workers to local `openai/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf` at `http://127.0.0.1:8081/v1`. Select `nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b` for the judge. The framer retains OpenRouter.
- [ ] Complete a supervised live research, Gemini, Resolve and Discord run. See prerequisites below.
- [ ] Enable only after that check. Live uploads remain outside this verification.

## Verification results

All commands below ran from the indicated checkout. All three Git whitespace checks passed. The test totals add up to 825.

### Automation-Agent

```powershell
D:\MLops\.venv\Scripts\ruff.exe check backend/ desktop_controller/ tests/ scripts/ --select F,E9
All checks passed!
D:\MLops\.venv\Scripts\python.exe -m pytest tests/ -q
607 passed in 141.79s (0:02:21)
```

The local unload API returned HTTP 200 with `{"running":false,"free_vram_mb":7891}` on an idle manager. The calibrated 32k profile retains CPU MoE 29, minimum free RAM/VRAM 9500/6500 MiB and the 9B fallback. A concurrent media smoke test initially held the real engine lock. The isolated regression run passed after the media process exited.

### ai-studio

```powershell
D:\MLops\.venv\Scripts\ruff.exe check pipeline tests scripts/episode_gate.py scripts/register_nightly_job.py --select F,E9
All checks passed!
.\.venv\Scripts\python.exe -m pytest tests -q
50 passed, 1 warning in 3.40s
.\.venv\Scripts\python.exe -m pipeline.runner --run-nightly --deadline-ist 07:00 --dry-run
dry-d53108addf12 AWAIT_APPROVAL D:\ai-studio\episodes\dry-d53108addf12\episode.json
```

The warning is a pydub audioop deprecation. The skill validator returned `Skill is valid!`. The [dry manifest](episodes/dry-d53108addf12/episode.json) points to a synthetic 16.000-second 1080x1920 H.264/AAC file validated with FFprobe. The fixture bypasses live providers, desktop interaction and Discord. Publishing it is forbidden.

The [real media sample](episodes/media_stage_smoke_0101/sample.mp4) uses an existing test keyframe, Qwen3-TTS CustomVoice, an added breath effect, four timed caption words and Wan 2.2 5B. FFprobe measured 49 H.264 frames at 704x1280 over 1.879988 seconds and 1.880000 seconds of AAC audio. Clip reuse passed a hash check. This is a short inference check, below the delivery minimum. Free VRAM returned to 7891 MiB between engines and at exit. The pipeline requires 7168 MiB before each handoff.

### Research-Agent

```powershell
D:\MLops\.venv\Scripts\ruff.exe check src tests --select F,E9
All checks passed!
D:\MLops\.venv\Scripts\python.exe -m pytest tests/ -q
168 passed in 10.49s
```

MiniMax timed out with HTTP 408. Nemotron returned HTTP 200 and a structured `INSUFFICIENT_EVIDENCE` verdict for an empty evidence set. A Windows asyncio SSL cleanup warning appeared on process exit, which returned zero. Local-worker tool calls were tested against a mock. The 35B worker and complete live brief and verification calls still need a machine with enough free memory.

## Studio entry points and CLI

- Use `.venv/Scripts/python.exe -m pipeline.runner` for orchestration. `scripts/episode_gate.py` is the read-only probe and `scripts/register_nightly_job.py` registers or updates the job. The runbook covers start, verify, resume, pause, emergency stop, evidence refresh and publishing.
- Existing audio workers are `workers/tts_worker.py` and `workers/qwen3_tts_runner.py`. Existing animation components are `workers/i2v_worker.py`, `workflows/wan22_i2v_api.json`, `scripts/start_comfyui.ps1` and `ComfyUI/.venv/Scripts/python.exe main.py`. Other available entry points include `workers/t2i_worker.py`, `run_test_reel.py`, `test_pipeline.py` and `mcp_studio_server.py`. The nightly pipeline uses Gemini for new keyframes. FFmpeg and FFprobe were exercised on PATH.
- Checked `codex --help` and `codex exec --help` with codex-cli 0.180.0. Live Astra returned `STUDIO_READY`. The command below shows the verified options. The editor generates repeated per-run `-c` overrides for the configured local server, restricted environment, single episode_edit tool, its approval mode and the private output directory. See [the invocation](pipeline/stages/stage_codex_resolve.py#L143) for the exact construction. No global Codex configuration changed.

```text
codex --no-daemon -a never exec --ignore-user-config -m gpt-6.3-astra --effort medium --ephemeral --no-read-memories --no-subagents --web-search disabled --sandbox read-only -C <episode-directory> -c <setting=value> ... -
```

## Before the first live night

1. Free enough host memory for Qwen without changing the calibrated limits. At the last probe 7912 MiB RAM and 7891 MiB VRAM were available. The GGUF plus 1024 MiB headroom also has to fit across both pools. Confirm the real worker and EvidenceLens responses before enabling.
2. Enable and verify Discord privately using the configured IDs and DPAPI vault. Confirm delivery to both channels and interaction authorization. Discord is currently disabled. The registration test did not connect a bot.
3. Verify the English Gemini app and the exact Neon (High Reasoning) and Nano Banana 3 controls in an unlocked supervised session. The windows-mcp 0.9.1 handshake and tool discovery succeeded. Selectors and downloads were tested with mocks only.
4. Fix Resolve scripting before relying on export. Codex reached the local MCP wrapper. Resolve 21.2.2.9 started headless but returned `{"running":true,"headless":true,"instances":1,"scripting_connected":false,"database_attached":null}`. No project or live export was created. Verify a scripting-capable edition, External scripting set to Local, an attached library and a successful supervised export. See the [local MCP guide](C:/Users/Kmai1/.codex/mcp/davinci-resolve-mcp/README.md#free-edition-in-app-bridge). The edit uses a Resolve intermediate and burns word captions with FFmpeg to avoid the installed subtitle placement crash guard.
5. Keep the review stop. Explicit approval of the matching MP4 and metadata is required before any further action. The operator must attach the reviewed file manually in each approved upload window. The installed MCP clipboard handles text and a generic Windows file picker is outside the window allowlist. Neither upload flow was run live.

## Local-only changes

The studio uv interpreter junction under `.cache/uv-python/cpython-3.12-windows-x86_64-none` now points to the installed uv CPython 3.12.16 runtime. Studio pytest and tzdata were installed. Missing Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice weights, speech tokenizer and Whisper assets were downloaded to the local cache. Wan weights were already present. Generated episodes, caches and the Automation-Agent database are local. An obsolete worker override was removed from the ignored Research-Agent environment file. No credential values are included here.

## Source change index

Each path is relative to the named repository. Modified line numbers identify new-side diff hunk starts. Added files list the full range. Local data and ignored runtime files are described above.

### Automation-Agent

- Modified [backend/api/routes/automations.py](C:/Users/Kmai1/Documents/GitHub/Automation-Agent/backend/api/routes/automations.py#L31) L31, L52
- Modified [backend/api/routes/models.py](C:/Users/Kmai1/Documents/GitHub/Automation-Agent/backend/api/routes/models.py#L7) L7, L23
- Added [backend/api/routes/studio.py](C:/Users/Kmai1/Documents/GitHub/Automation-Agent/backend/api/routes/studio.py#L1) L1-L96
- Modified [backend/automation/scheduler.py](C:/Users/Kmai1/Documents/GitHub/Automation-Agent/backend/automation/scheduler.py#L497) L497
- Modified [backend/automation/worker.py](C:/Users/Kmai1/Documents/GitHub/Automation-Agent/backend/automation/worker.py#L25) L25, L54, L243, L399
- Modified [backend/execution/win_job.py](C:/Users/Kmai1/Documents/GitHub/Automation-Agent/backend/execution/win_job.py#L428) L428
- Modified [backend/integrations/discord_bot.py](C:/Users/Kmai1/Documents/GitHub/Automation-Agent/backend/integrations/discord_bot.py#L196) L196, L227, L235, L239, L499
- Modified [backend/main.py](C:/Users/Kmai1/Documents/GitHub/Automation-Agent/backend/main.py#L33) L33, L302
- Modified [backend/providers/llama_manager.py](C:/Users/Kmai1/Documents/GitHub/Automation-Agent/backend/providers/llama_manager.py#L29) L29, L238
- Modified [backend/storage/db.py](C:/Users/Kmai1/Documents/GitHub/Automation-Agent/backend/storage/db.py#L13) L13
- Modified [backend/storage/repository.py](C:/Users/Kmai1/Documents/GitHub/Automation-Agent/backend/storage/repository.py#L30) L30
- Modified [config/models.yaml](C:/Users/Kmai1/Documents/GitHub/Automation-Agent/config/models.yaml#L207) L207
- Added [tests/test_studio.py](C:/Users/Kmai1/Documents/GitHub/Automation-Agent/tests/test_studio.py#L1) L1-L183

### ai-studio

- Modified [.gitignore](D:/ai-studio/.gitignore#L248) L248
- Added [AI_STUDIO_AUTOMATION_TODO.md](D:/ai-studio/AI_STUDIO_AUTOMATION_TODO.md#L1) L1
- Added [AUTOMATION_RUNBOOK.md](D:/ai-studio/AUTOMATION_RUNBOOK.md#L1) L1-L82
- Added [pipeline/__init__.py](D:/ai-studio/pipeline/__init__.py#L1) L1-L1
- Added [pipeline/checkpoints.py](D:/ai-studio/pipeline/checkpoints.py#L1) L1-L92
- Added [pipeline/deadline.py](D:/ai-studio/pipeline/deadline.py#L1) L1-L32
- Added [pipeline/dry_run.py](D:/ai-studio/pipeline/dry_run.py#L1) L1-L105
- Added [pipeline/gpu_mutex.py](D:/ai-studio/pipeline/gpu_mutex.py#L1) L1-L70
- Added [pipeline/publisher.py](D:/ai-studio/pipeline/publisher.py#L1) L1-L69
- Added [pipeline/resolve_mcp.py](D:/ai-studio/pipeline/resolve_mcp.py#L1) L1-L161
- Added [pipeline/runner.py](D:/ai-studio/pipeline/runner.py#L1) L1-L262
- Added [pipeline/runtime.py](D:/ai-studio/pipeline/runtime.py#L1) L1-L184
- Added [pipeline/schemas.py](D:/ai-studio/pipeline/schemas.py#L1) L1-L108
- Added [pipeline/stages/__init__.py](D:/ai-studio/pipeline/stages/__init__.py#L1) L1-L1
- Added [pipeline/stages/media_audio.py](D:/ai-studio/pipeline/stages/media_audio.py#L1) L1-L157
- Added [pipeline/stages/stage_audio_video.py](D:/ai-studio/pipeline/stages/stage_audio_video.py#L1) L1-L260
- Added [pipeline/stages/stage_codex_resolve.py](D:/ai-studio/pipeline/stages/stage_codex_resolve.py#L1) L1-L205
- Added [pipeline/stages/stage_gemini_assets.py](D:/ai-studio/pipeline/stages/stage_gemini_assets.py#L1) L1-L164
- Added [pipeline/stages/stage_gemini_script.py](D:/ai-studio/pipeline/stages/stage_gemini_script.py#L1) L1-L180
- Added [pipeline/stages/stage_research.py](D:/ai-studio/pipeline/stages/stage_research.py#L1) L1-L125
- Added [pipeline/stages/stage_review_publish.py](D:/ai-studio/pipeline/stages/stage_review_publish.py#L1) L1-L83
- Added [pipeline/supervised_ui.py](D:/ai-studio/pipeline/supervised_ui.py#L1) L1-L388
- Added [scripts/episode_gate.py](D:/ai-studio/scripts/episode_gate.py#L1) L1-L38
- Added [scripts/register_nightly_job.py](D:/ai-studio/scripts/register_nightly_job.py#L1) L1-L101
- Added [skills/viral-editing-playbook/SKILL.md](D:/ai-studio/skills/viral-editing-playbook/SKILL.md#L1) L1-L23
- Added [tests/test_audio_video.py](D:/ai-studio/tests/test_audio_video.py#L1) L1-L155
- Added [tests/test_pipeline_state_machine.py](D:/ai-studio/tests/test_pipeline_state_machine.py#L1) L1-L470
- Added [tests/test_supervised_ui.py](D:/ai-studio/tests/test_supervised_ui.py#L1) L1-L346

### Research-Agent

- Modified [.env.example](C:/Users/Kmai1/Documents/GitHub/Research-Agent/.env.example#L16) L16
- Modified [README.md](C:/Users/Kmai1/Documents/GitHub/Research-Agent/README.md#L84) L84, L101, L103, L106
- Modified [src/evidencelens/config.py](C:/Users/Kmai1/Documents/GitHub/Research-Agent/src/evidencelens/config.py#L11) L11, L16, L35
- Modified [src/evidencelens/evals/runner.py](C:/Users/Kmai1/Documents/GitHub/Research-Agent/src/evidencelens/evals/runner.py#L7) L7, L265, L297
- Modified [src/evidencelens/llm_client.py](C:/Users/Kmai1/Documents/GitHub/Research-Agent/src/evidencelens/llm_client.py#L28) L28, L222, L271
- Modified [tests/test_phase1.py](C:/Users/Kmai1/Documents/GitHub/Research-Agent/tests/test_phase1.py#L394) L394, L414, L426, L445, L448, L454, L458, L460, L487, L609, L734
- Modified [tests/test_phase2.py](C:/Users/Kmai1/Documents/GitHub/Research-Agent/tests/test_phase2.py#L16) L16, L84, L113, L120
- Modified [tests/test_phase3.py](C:/Users/Kmai1/Documents/GitHub/Research-Agent/tests/test_phase3.py#L17) L17, L18, L86, L103, L110
- Modified [tests/test_phase4.py](C:/Users/Kmai1/Documents/GitHub/Research-Agent/tests/test_phase4.py#L21) L21, L23, L39, L85, L102, L109
- Modified [tests/test_phase5.py](C:/Users/Kmai1/Documents/GitHub/Research-Agent/tests/test_phase5.py#L27) L27, L29, L102, L119, L126, L1798, L1806

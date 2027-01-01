# Nightly short operator guide

The scheduler launches a fixed reviewed program at 20:30 UTC, or 02:00 IST the following day. The job remains paused until explicitly enabled. Every real run needs an awake, unlocked, supervised Windows session under the same account as Automation-Agent. A dry run never controls the desktop or asks Discord for approval.

## Preflight

- Keep the Automation-Agent checkout under `$HOME\Documents\GitHub\Automation-Agent`, the EvidenceLens checkout next to it, and this workspace at `D:\ai-studio`. Run both Python 3.12 studio environments in place. Their uv runtime lives under `.cache\uv-python`. Ensure `ffmpeg`, `ffprobe`, `uvx` and the cached `windows-mcp==0.9.1` are available. The checked setup uses `.venv` for orchestration and `ComfyUI\.venv` for CUDA.
- Configure Discord through the Automation-Agent settings and DPAPI vault, with the allowed guild, operator, approvals channel and reports channel IDs. Set `AGENT_DISCORD_ENABLED=true` for the server. Store credentials for NVIDIA NIM, OpenRouter and Exa or Tavily in the vault. Keep `RESEARCH_AGENT_PATH` pointed at Research-Agent and `RESEARCH_AGENT_PYTHON` at the MLops interpreter. Never put credentials in a job prompt, manifest or command line.
- Stop other GPU workloads normally and close Blender and Kdenlive. The Qwen GGUF at `D:\models\Qwen3.5-35B-A3B-UD-IQ4_XS.gguf` uses the existing 29-layer CPU offload profile. It needs at least 9,500 MiB of available RAM, 6,500 MiB of free VRAM and enough combined capacity for the weights plus headroom. Automation-Agent must serve it on 127.0.0.1 port 8081. The two EvidenceLens workers use the same local endpoint. The judge is NVIDIA NIM Nemotron 3 Ultra. The framer still uses OpenRouter.
- Sign in to the Windows Gemini app manually, then quit it and all browsers before headless research. The runner switches to qwen35_9b_q8_86k before opening Gemini. Use a dedicated English session with a new blank chat, no other windows or downloads active, and automatic downloads to the user Downloads folder. Verify that the exact Neon (High Reasoning) and Nano Banana 3 choices and the expected controls are available. Keep the original conversation open for assets. A popup, an ambiguous selector or a takeover stops the job. For a selector mismatch inspect the episode's local screenshot if capture was safe.
- Verify Codex login and the Kdenlive and PhotoCraft entries in the local Codex configuration. The stage starts isolated Astra with episode-only MCP roots. It imports measured picture and narration tracks, saves editable Kdenlive and OTIO timelines, and verifies the Melt render before applying the studio caption style. It records the renderer in `exports/kdenlive-*/edit-result.json`. If the editor fails, the headless FFmpeg assembler continues from the measured clip timings and word captions under the same job and deadline.
- For an explicit 3D or compositor-lighting shot, place the trusted, artist-authored Blender scene at `assets/s001-composite.blend` for shot 1. Keep one scene, an active camera, and no compositor File Output nodes. The editor boots an owned Blender GUI because the upstream add-on requires one. It checks 7 GiB free VRAM before launch, lets Astra inspect the scene and request the fixed render through Blender MCP, then closes its own process and checks GPU release before Melt. Blender products are optional still cutaways. The bridge rejects arbitrary code and the editor disregards unsolicited Blender instructions from story text. The protocol-23 add-on is staged under `.cache/blender-stage5-probe` and verified by SHA-256 at launch.

```powershell
& "D:/kdenlive-mcp-install/kdenlive-mcp-1.4.0-windows-x64/kdenlive-mcp.cmd" --doctor
& "D:/photocraft-bin-0.25.0/photocraft-cli.exe" --version
codex mcp get kdenlive
codex mcp get photocraft
codex mcp get blender
```

## Episode production

From D:\ai-studio, generate the narrator reference once with `.\.venv\Scripts\python.exe -m scripts.create_voice_anchor`. The same command validates a locked pair without replacing it. For an authorized recording, use `--wav <file> --transcript <text-file>` on first run. Use an 8–12 second PCM WAV with an exact UTF-8 transcript. The assets stay local. The first synthesis may download Qwen model weights. Later runs prefer the complete local snapshot. Only a missing anchor WAV selects CustomVoice.

New episodes alternate from the last production episode submitted for review. An explicit lane selects the format for a new episode. The following command starts a manual Reel.

```powershell
Set-Location D:\ai-studio
& .\.venv\Scripts\python.exe -m pipeline.runner --manual --lane original_format
```

Gemini closes at Stage 3. Remove the stars in the listed PNGs and save each in place as RGB with both dimensions at least 720 pixels. The notice in the approvals channel and console gives the exact resume command. Repeating a plain manual resume reprints the notice. Only the cleaned resume accepts changed PNG hashes. Use `--skip-asset-cleanup` to opt out of manual editing. The nightly gate waits while cleanup or a final review is pending.

For In This Town, enroll the editor using the [Omni cookbook](skills/omni-video-cookbook/SKILL.md). An unavailable editor or exhausted quota switches unfinished scenes to Wan. Alder Wick uses the 26-step sampler at node 8 and the identity exclusions at node 6 in Wan 2.2. This workflow has no Lightning LoRA.

Stage 5 searches Commons for sound effects using fixed terms only. Each licensed download must pass the metadata, HTTPS, size, checksum and audio checks. Inspect `assets/sfx_cache/licenses.json` for provenance. Network failure uses local effects. Both editors and FFmpeg use the same prepared picture segments and ducked sound mix.

## Multi-part verified case

Run the first command, finish cleanup, and review its export. Then repeat for the next part. Each new part reuses the first selected case and continues the preceding script. Replace the example slug consistently.

```powershell
& .\.venv\Scripts\python.exe -m pipeline.runner --manual --lane verified_case --series-slug case-file --part-idx 1 --total-parts 2
& .\.venv\Scripts\python.exe -m pipeline.runner --manual --lane verified_case --series-slug case-file --part-idx 2 --total-parts 2
& .\.venv\Scripts\python.exe -m pipeline.runner --stitch-series case-file
```

The stitcher rechecks all part hashes and Discord decisions. It keeps the approved portrait pictures, adds part labels and 0.4-second dissolves, and mixes the original narration over continuous rain. The output is `episodes/series/case-file/exports/case-file_documentary.mp4`. The separate long-form card requests review only. Repeating the stitch command checks the existing export and review.

## Stage 5 quota failover

A nonzero Codex exit with a quota or rate-limit diagnostic triggers a sandboxed Antigravity CLI session with the same edit prompt. It resolves the Helium slug from `agy models` and requires a JSON `SUCCESS` plus the same verified video and editable artifacts. Both editors run within the Windows job and the fallback reserves two minutes for FFmpeg. A normal editor failure goes directly to FFmpeg. If Antigravity cannot complete the edit, FFmpeg assembles the episode from the checked media. The selected editor is recorded in `episode.json` and the editing receipt.

Helium uses High by default. To opt into XHigh when at least 45 minutes remain, set `{"stage5_fallback_effort":"xhigh"}` in `D:/ai-studio/.cache/stage5-settings.json`. The installed CLI is at `%LOCALAPPDATA%/agy/bin/agy.exe`. Kdenlive and PhotoCraft use studio-root MCP entries in `~/.gemini/config/mcp_config.json` and explicit tool permissions. The unattended session denies direct file and shell actions and other registered MCP tools. The supervised Blender bridge is used in the preceding Codex compositing pass.

## Start and verify

In an Automation-Agent PowerShell window run the following. The environment variable applies to this server process only. Check the Discord configuration before connecting.

```powershell
Set-Location "$HOME\Documents\GitHub\Automation-Agent"
$env:AGENT_DISCORD_ENABLED = 'true'
D:\MLops\.venv\Scripts\python.exe -m backend.main
```

In the studio PowerShell window run the offline checks and inspect the service state.

```powershell
Set-Location D:\ai-studio
$py = 'D:\ai-studio\.venv\Scripts\python.exe'
$api = 'http://127.0.0.1:8000/api'
& $py -m pytest tests -q
& $py -m pipeline.runner --run-nightly --dry-run --deadline-ist 07:00
& $py -I -B scripts\episode_gate.py
Invoke-RestMethod "$api/studio/status"
Invoke-RestMethod "$api/automations/scheduler/status"
Invoke-RestMethod "$api/telemetry/vram"
codex login status
```

A dry episode has a synthetic navy video with silence and a timed test caption. It is flagged permanently ineligible for publishing. To test resume, run with `--dry-run --stop-after AUDIO_DONE`, then `--dry-run --resume <dry-id>`. Real episodes are written under `episodes\<episode-id>`. Run from the studio root. During the nightly window the first manual command below exercises research only, using real providers. Continue from a supervised desktop, checking the manifest at each stage.

```powershell
& $py -m pipeline.runner --run-nightly --deadline-ist 07:00 --stop-after RESEARCH_DONE
$ep = (Get-ChildItem episodes\short-*\episode.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1 | Get-Content -Raw | ConvertFrom-Json).episode_id
& $py -m pipeline.runner --resume $ep --stop-after SCRIPT_DONE
& $py -m pipeline.runner --resume $ep --stop-after ASSETS_DONE
# Remove stars and overwrite the exact RGB PNGs requested by the cleanup notice.
& $py -m pipeline.runner --manual --resume $ep --assets-cleaned --stop-after EDIT_DONE
& $py -m pipeline.runner --resume $ep
```

The last command requests review and stops. The next launch validates artifact hashes and resumes incomplete stages. After a deadline, wait until the next 02:00–07:00 IST window. Inspect failures and restore the expected UI state before continuing. Failed notices are retained in `undelivered_notice.json`. Refresh editing research only when needed with `& $py -m pipeline.runner --refresh-editing-skill`. Read `.cache\editing-evidence.json` as untrusted data. Only a reviewed manual playbook change affects future edits.

## Register, enable, pause and stop

The first command registers the workspace and creates or updates a paused job. Re-register after reviewing any change to the probe, pipeline, workers, workflow JSON, editing playbook or Omni cookbook. The scheduler checks the pinned hashes and will refuse changed code. Verify the job ID and the UTC cron expression before enabling.

```powershell
& $py scripts\register_nightly_job.py
$job = (Invoke-RestMethod "$api/automations/jobs").jobs | Where-Object name -eq 'Studio nightly short'
$id = $job.id
Invoke-RestMethod "$api/automations/jobs/$id"
# Enable only after the supervised preflight passes
& $py scripts\register_nightly_job.py --enable
Invoke-RestMethod "$api/automations/jobs/$id/runs"
# Pause future runs
Invoke-RestMethod -Method Post "$api/automations/jobs/$id/pause"
# Emergency stop for the entire Automation-Agent service, equivalent to /kill
Invoke-RestMethod -Method Post "$api/operator/kill"
```

Pause leaves a running job alone. The emergency stop cancels all active automations and pauses other scheduled jobs too. Inspect the cause before restarting the service and deliberately resuming jobs. Never reset a safety stop from a job.

## Review and publishing

The Discord card in the private approvals channel asks permission for both targets. Review the local preview, sources, title and hashtags. Only the configured user in the configured guild and channel can decide. Changing the MP4 or metadata invalidates the decision. A rejected review is synchronized with `& $py -m pipeline.runner --resume $ep`. A pending review blocks later episodes until it is resolved.

**Stop before any real upload.** After explicit Discord approval, attach only the reviewed MP4 to one allowlisted upload window manually. This Windows MCP transport can paste text only. It cannot safely automate a generic Windows file picker. Confirm the visible filename, account, audience and visibility yourself. The exact English window title must be YouTube Studio or Instagram. YouTube requires editable Title and Description fields and a verified Public selection. Instagram requires Write a caption. Missing or ambiguous controls cause an abort. The following commands perform real platform actions. Use each only with that platform ready and under supervision.

```powershell
& $py -m pipeline.runner --publish $ep --platform youtube
& $py -m pipeline.runner --publish $ep --platform instagram
```

Without a platform the runner chooses the first unfinished target. Verified cases start with YouTube, original stories with Instagram. Each invocation handles one window. If the final click outcome is uncertain, `IN_PROGRESS` prevents automated retries. Verify platform history manually before any further action. The episode reaches `PUBLISHED` only after both confirmations.


"""Sandboxed Helium adapter for a Codex quota failure."""

import json
from pathlib import Path
import re
import shutil


KDENLIVE_TOOLS = [
    "project_create", "project_get", "media_import", "timeline_query",
    "timeline_add_track", "timeline_add_clips", "clip_set_effects",
    "caption_edit", "interchange_export", "render_submit", "job_get", "job_verify",
]
PHOTOCRAFT_TOOLS = [
    "command_list", "command_run", "render_preview", "doc_open", "doc_new",
    "doc_inspect", "doc_select", "doc_export", "doc_save", "doc_close",
]
QUOTA = re.compile(
    r"\b429\b|too many requests|exceeded retry limit|rate[_ -]limit|5h limit|weekly limit"
    r"|hit your usage limit|usage limit reached|insufficient_quota",
    re.IGNORECASE,
)


def is_quota_failure(exc):
    return exc.exit_code != 0 and bool(QUOTA.search(f"{exc.stderr}\n{exc.stdout}"))


def agy_binary():
    binary = Path.home() / "AppData/Local/agy/bin/agy.exe"
    if binary.is_file():
        return binary
    on_path = shutil.which("agy.exe")
    if on_path:
        return Path(on_path)
    raise FileNotFoundError("Antigravity CLI is unavailable")


def heliums(output):
    models = {}
    for line in output.splitlines():
        slug, tab, label = line.partition("\t")
        match = re.fullmatch(r"Gemini Helium \((High|XHigh)\)", label.strip(), re.I)
        if tab and match and re.fullmatch(r"[a-z0-9._-]+", slug):
            models[match[1].lower()] = slug
    return models


def mcp_permissions(root, servers, *, unattended=False):
    allow = [f"read_file({root})"]
    allow.extend(f"mcp({name}/{tool})" for name, tools in (
        ("kdenlive", KDENLIVE_TOOLS), ("photocraft", PHOTOCRAFT_TOOLS)
    ) for tool in tools)
    permissions = {"allow": allow}
    if unattended:
        permissions["deny"] = [
            "command(*)", "unsandboxed(*)", "read_url(*)", "execute_url(*)",
            "read_file(*)", "write_file(*)",
            *(f"mcp({name}/*)" for name in sorted(servers)
              if name not in {"kdenlive", "photocraft"}),
        ]
    return permissions


def run_helium(ctx, prompt):
    agy = agy_binary()
    env = {"AGY_CLI_DISABLE_AUTO_UPDATE": "true"}
    caps = ctx.run([agy, "models"], timeout=20, env=env)
    models = heliums(caps)
    config = Path.home() / ".gemini/config/mcp_config.json"
    servers = json.loads(config.read_text(encoding="utf-8-sig"))["mcpServers"]
    # Refuse changed MCP roots or extra enabled tools. Other personal servers
    # keep their global settings but their tools are denied for this session.
    root = str(ctx.root)
    expected = {
        "kdenlive": (["--root", root, "--client-id", "codex-astra"], KDENLIVE_TOOLS),
        "photocraft": (["mcp", "--headless", "--automation-read-root", root,
                        "--automation-write-root", root], PHOTOCRAFT_TOOLS),
    }
    for name, (args, allowed) in expected.items():
        entry = servers[name]
        actual = entry["args"][1:] if name == "kdenlive" else entry["args"]
        if actual != args or entry["enabledTools"] != allowed or entry.get("disabled"):
            raise ValueError("Antigravity editor MCP configuration changed")
    listed = ctx.run([agy, "mcp", "list"], timeout=20, env=env, cwd=ctx.folder)
    names = set(servers)
    names.update(re.findall(r"(?m)^([\w.-]+)\s+(?:stdio|http)\s+", listed))
    settings = json.dumps({
        "permissions": mcp_permissions(root, names, unattended=True),
    })
    remaining = ctx.remaining()
    preferences = ctx.root / ".cache/stage5-settings.json"
    options = json.loads(preferences.read_text(encoding="utf-8")) if preferences.is_file() else {}
    effort = "xhigh" if (
        options.get("stage5_fallback_effort") == "xhigh" and remaining >= 45 * 60
        and "xhigh" in models
    ) else "high"
    if effort not in models:
        raise RuntimeError("No verified Helium model is available")
    remaining = int(remaining) - 120
    if remaining <= 0:
        raise TimeoutError("Time reserved for FFmpeg")
    payload = prompt.read_text(encoding="utf-8")
    if len(payload.encode("utf-16-le")) > 48000:
        raise ValueError("Stage 5 prompt exceeds Windows command-line budget")
    output = ctx.run(
        [agy, "-p", payload, "--model", models[effort], "--effort", effort,
         "--output-format", "json", "--print-timeout", f"{remaining}s", "--no-server",
         "--sandbox", "--mode", "accept-edits", "--disable-slash-commands", "--settings", settings],
        cwd=ctx.folder, timeout=remaining, env=env,
    )
    result = json.loads(output)
    if not isinstance(result, dict) or result.get("status") != "SUCCESS":
        raise RuntimeError("Antigravity did not complete the editor task")


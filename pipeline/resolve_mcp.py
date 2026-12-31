"""Episode-scoped stdio facade over the installed, guarded DaVinci Resolve MCP."""

import json
import os
from pathlib import Path
import sys

READ = {
    "resolve_control": {"runtime_mode"},
    "project_manager": {"list", "get_current"},
    "project_settings": {"get_setting"},
    "media_pool_item": {"get_clip_property"},
    "timeline": {"get_current", "get_items", "probe_timeline_structure"},
    "render": {
        "get_formats",
        "get_codecs",
        "list_jobs",
        "get_job_status",
        "verify_output",
    },
}


class Session:
    def __init__(self, server, folder):
        self.server = server
        self.out = folder.resolve()
        self.episode = self.out.parent.parent
        self.project = "Short-" + self.out.name
        self.created = False
        self.ready = False
        self.job = None

    def call(self, tool, action, params):
        if tool == "resolve_control" and action == "runtime_mode":
            info = self.server.resolve_control(action, {})
            keys = (
                "running",
                "headless",
                "instances",
                "scripting_connected",
                "database_attached",
            )
            self.ready = (
                all(
                    info.get(k) is True
                    for k in (
                        "running",
                        "headless",
                        "scripting_connected",
                        "database_attached",
                    )
                )
                and info.get("instances") == 1
            )
            summary = {k: info.get(k) for k in keys}
            (self.out / "resolve-status.json").write_text(
                json.dumps(summary), encoding="utf-8"
            )
            return summary
        if not self.ready:
            raise PermissionError("No verified headless connection")
        if tool == "project_manager" and action == "create" and not self.created:
            result = self.server.project_manager(action, {"name": self.project})
            self.created = result.get("success") is True
            return result
        if not self.created and tool != "project_manager":
            raise PermissionError("Create the isolated project first")
        if (
            self.created
            and self.server.project_manager("get_current", {}).get("name")
            != self.project
        ):
            raise PermissionError("Project changed")
        if action in READ.get(tool, set()):
            return getattr(self.server, tool)(action, params)
        if not self.created:
            raise PermissionError("No episode project")
        if tool == "project_settings" and action == "set_setting":
            values = {
                "timelineResolutionWidth": "1080",
                "timelineResolutionHeight": "1920",
                "timelineFrameRate": "24",
            }
            return self.server.project_settings(
                action, {"name": params["name"], "value": values[params["name"]]}
            )
        if tool == "media_pool" and action == "safe_import_media":
            paths = [Path(p).resolve(strict=True) for p in params["paths"]]
            allowed = {
                *self.episode.glob("clips/s*.mp4"),
                self.episode / "audio/narration.wav",
            }
            if not paths or not set(paths) <= allowed:
                raise PermissionError("Only episode media may be imported")
            return self.server.media_pool(
                action,
                {
                    "paths": list(map(str, paths)),
                    "dry_run": params.get("dry_run", True),
                },
            )
        if tool == "media_pool" and action == "create_timeline":
            return self.server.media_pool(action, {"name": self.project})
        if tool == "media_pool" and action == "append_to_timeline":
            return self.server.media_pool(action, {"clip_infos": params["clip_infos"]})
        if tool == "project_manager" and action == "save":
            return self.server.project_manager(action, {})
        if tool == "render" and action == "prepare_render_job" and not self.job:
            result = self.server.render(
                action,
                {
                    "target_dir": str(self.out),
                    "custom_name": "edit",
                    "require_temp_target": False,
                    "format": "mp4",
                    "codec": params["codec"],
                    "dry_run": params.get("dry_run", True),
                    "settings": {
                        "SelectAllFrames": True,
                        "ExportVideo": True,
                        "ExportAudio": True,
                        "ExportSubtitle": False,
                        "UseUniqueFilenames": False,
                        "FormatWidth": 1080,
                        "FormatHeight": 1920,
                        "FrameRate": 24,
                    },
                },
            )
            self.job = result.get("job_id")
            return result
        if tool == "render" and action == "start" and self.job:
            return self.server.render(action, {"job_ids": [self.job]})
        if tool == "resolve_control" and action == "quit":
            return self.server.resolve_control(action, {})
        raise PermissionError("Action outside the studio playbook")


def main():
    from mcp.server.fastmcp import FastMCP

    path = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(path.parent.parent))
    sys.path.append(str(Path(os.environ["RESOLVE_SCRIPT_API"]) / "Modules"))
    from src import server

    server._destructive_hook.require_safety_providers()
    session = Session(server, Path(os.environ["DAVINCI_RESOLVE_MCP_OUTPUT_DIR"]))
    mcp = FastMCP("Studio edit")

    @mcp.tool()
    def episode_edit(tool: str, action: str, params: dict | None = None) -> str:
        """Call one allowed DaVinci Resolve MCP tool.action with the playbook parameters."""
        return json.dumps(session.call(tool, action, params or {}), default=str)

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

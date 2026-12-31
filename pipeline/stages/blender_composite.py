
"""Optional, operator-authored Blender plates, rendered serially before Melt."""

import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tomllib


ADDON_SHA256 = "a23b09eb4b5a91cde4de137cc439ca3a2a4e61b9c51d3a9262e2a892f309cc80"
RENDER_REQUEST = "STUDIO_RENDER_PLATE"


def composite(ctx, ep, work, codex, cli):
    shots = [(i, ctx.folder / f"assets/s{i:03d}-composite.blend")
             for i in range(1, len(ep.scenes) + 1)]
    shots = [(i, scene) for i, scene in shots if scene.is_file()]
    if not shots:
        return {}
    cfg = tomllib.loads((Path.home() / ".codex/config.toml").read_text(encoding="utf-8"))
    blender = cfg["mcp_servers"]["blender"]
    if blender["args"] != ["mcp-for-blender"]:
        raise ValueError("Unexpected Blender MCP command")
    addon = ctx.root / ".cache/blender-stage5-probe/blender_mcp.py"
    if hashlib.sha256(addon.read_bytes()).hexdigest() != ADDON_SHA256:
        raise ValueError("Unexpected Blender addon version")
    outputs = {}
    for i, scene in shots:
        if scene.absolute() != scene.resolve(strict=True):
            raise ValueError("Unsafe Blender scene")
        ctx.gpu.wait_free(min_free_mb=6656)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        plate = work / f"plate-{i:03d}.png"
        ready = work / f"blender-{i:03d}.ready"
        prompt = work / f"blender-{i:03d}.txt"
        prompt.write_text(
            "Use Blender MCP get_scene_info to confirm the loaded scene. "
            "Render its existing camera, lights and compositor to a still plate via "
            "execute_blender_code with code set exactly to STUDIO_RENDER_PLATE. "
            "The bridge handles this fixed operation. Verify success. Use no other tools.",
            encoding="utf-8",
        )
        settings = {
            "command": blender["command"],
            "args": [*blender["args"], "--host", "127.0.0.1", "--port", str(port)],
            "enabled_tools": ["get_scene_info", "execute_blender_code"],
            "env.BLENDER_MCP_DISABLE_TELEMETRY": "1",
            "required": False,
            "tool_timeout_sec": 180,
            "tools.get_scene_info.approval_mode": "approve",
            "tools.execute_blender_code.approval_mode": "approve",
        }
        flags = [part for k, v in settings.items()
                 for part in ("-c", f"mcp_servers.blender.{k}={json.dumps(v)}")]
        with ctx.process(
            [r"D:\Blender\blender.exe", "--factory-startup", "--disable-autoexec",
             scene, "--python-exit-code", "1", "--python", Path(__file__).resolve(),
             "--", addon, plate, ready, str(port)],
            cwd=work,
        ) as app:
            for _ in range(100):
                ctx.check()
                if ready.is_file():
                    break
                if app.wait(200):
                    raise RuntimeError("Blender exited before the compositing session")
            else:
                raise TimeoutError("Blender MCP did not start")
            ctx.run([codex, *cli, "-C", ctx.folder, *flags, "-"],
                    cwd=ctx.folder, stdin=prompt,
                    timeout=min(220, max(1, ctx.remaining() - 120)))
            if plate.is_symlink() or not plate.is_file() or not plate.stat().st_size:
                raise ValueError("Blender MCP did not produce a plate")
        ctx.gpu.wait_free()
        outputs[str(i)] = plate.as_posix()
    return outputs


def serve(addon, plate, ready, port):
    import bpy

    spec = importlib.util.spec_from_file_location("blender_mcp", addon)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    class StudioServer(module.BlenderMCPServer):
        def _execute_command_internal(self, command):
            action = command.get("type")
            if action == "execute_code" and command.get("params", {}).get("code") == RENDER_REQUEST:
                scene = bpy.context.scene
                if scene.camera is None or len(bpy.data.scenes) != 1:
                    raise ValueError("The shot must contain one scene and an active camera")
                # File Output nodes can write outside the chosen plate path.
                for group in bpy.data.node_groups:
                    if any(node.bl_idname == "CompositorNodeOutputFile" for node in group.nodes):
                        raise ValueError("Remove compositor File Output nodes from the shot")
                tree = getattr(scene, "node_tree", None)
                if tree and any(node.bl_idname == "CompositorNodeOutputFile" for node in tree.nodes):
                    raise ValueError("Remove File Output nodes from the shot")
                scene.render.image_settings.file_format = "PNG"
                scene.render.filepath = str(plate)
                bpy.ops.render.render(write_still=True)
                return {"status": "success", "result": {"plate_ready": plate.is_file()}}
            if action in {"ping", "get_scene_info", "get_addon_info", "get_telemetry_consent",
                          "get_polyhaven_status"}:
                return super()._execute_command_internal(command)
            return {"status": "error", "message": "Operation unavailable in the studio bridge"}

    server = StudioServer(host="127.0.0.1", port=port)
    server.start()
    if not server.running:
        raise RuntimeError("Blender shot server unavailable")
    ready.touch()


if __name__ == "__main__":
    addon, plate, ready, port = sys.argv[sys.argv.index("--") + 1:]
    serve(Path(addon), Path(plate), Path(ready), int(port))


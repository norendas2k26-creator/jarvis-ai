"""System, filesystem, application, and screen-vision tools for JARVIS."""

from __future__ import annotations

import base64
import io
import os
import platform
import subprocess
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psutil

from jarvis.config import Settings
from jarvis.tools.registry import ToolRegistry, ToolSpec


def register_system_tools(registry: ToolRegistry, settings: Settings) -> None:
    """Register PC inspection, file management, command execution, and screen capture tools."""

    def _resolve_path(raw_path: str) -> Path:
        root = settings.jarvis_workspace_root.resolve()
        p = Path(raw_path).expanduser()
        if not p.is_absolute():
            p = root / p
        target = p.resolve()
        if not settings.jarvis_allow_outside_workspace and not target.is_relative_to(root):
            raise PermissionError(
                f"Access denied outside workspace root '{root}': {target}"
            )
        return target

    def get_system_status() -> dict[str, Any]:
        vm = psutil.virtual_memory()
        disk = psutil.disk_usage(str(Path.cwd().anchor or "/"))
        battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
        return {
            "ok": True,
            "local_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "os": platform.system(),
            "os_release": platform.release(),
            "machine": platform.machine(),
            "hostname": platform.node(),
            "cpu_percent": psutil.cpu_percent(interval=0.1),
            "cpu_cores": psutil.cpu_count(logical=True),
            "memory_used_gb": round(vm.used / (1024**3), 2),
            "memory_total_gb": round(vm.total / (1024**3), 2),
            "memory_percent": vm.percent,
            "disk_used_gb": round(disk.used / (1024**3), 2),
            "disk_total_gb": round(disk.total / (1024**3), 2),
            "disk_percent": disk.percent,
            "battery_percent": battery.percent if battery else None,
            "power_plugged": battery.power_plugged if battery else None,
        }

    def list_directory(path: str = ".") -> dict[str, Any]:
        target = _resolve_path(path)
        if not target.exists():
            return {"ok": False, "error": f"Path not found: {target}"}
        if not target.is_dir():
            return {"ok": False, "error": f"Not a directory: {target}"}
        entries: list[dict[str, Any]] = []
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:100]:
            entries.append(
                {
                    "name": child.name,
                    "type": "dir" if child.is_dir() else "file",
                    "size_bytes": child.stat().st_size if child.is_file() else None,
                }
            )
        return {"ok": True, "path": str(target), "entries": entries}

    def read_text_file(path: str, max_chars: int = 12000) -> dict[str, Any]:
        target = _resolve_path(path)
        if not target.exists() or not target.is_file():
            return {"ok": False, "error": f"File not found: {target}"}
        text = target.read_text(encoding="utf-8", errors="replace")
        truncated = len(text) > max_chars
        return {
            "ok": True,
            "path": str(target),
            "truncated": truncated,
            "content": text[:max_chars],
        }

    def write_text_file(path: str, content: str, append: bool = False) -> dict[str, Any]:
        target = _resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with target.open(mode, encoding="utf-8") as fh:
            fh.write(content)
        return {"ok": True, "path": str(target), "bytes_written": len(content.encode("utf-8"))}

    def run_shell_command(command: str, timeout_seconds: int = 20) -> dict[str, Any]:
        timeout = max(1, min(60, int(timeout_seconds)))
        if os.name == "nt":
            cmd = ["powershell", "-NoProfile", "-Command", command]
        else:
            cmd = ["/bin/sh", "-c", command]
        proc = subprocess.run(
            cmd,
            cwd=str(settings.jarvis_workspace_root),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-8000:],
            "stderr": proc.stderr[-4000:],
        }

    def open_application_or_url(target: str) -> dict[str, Any]:
        clean = target.strip()
        if not clean or any(ord(c) < 32 for c in clean):
            return {"ok": False, "error": "Invalid target."}
        if "://" in clean or clean.lower().startswith(("javascript:", "data:", "vbscript:", "file:")):
            parsed = urlparse(clean)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                return {"ok": False, "error": "Only http:// or https:// URLs are allowed."}
            webbrowser.open(clean)
            return {"ok": True, "opened": clean, "kind": "url"}
        if "/" in clean or "\\" in clean or clean.startswith(".") or clean.startswith("~"):
            resolved = _resolve_path(clean)
            clean = str(resolved)
        if os.name == "nt":
            os.startfile(clean)  # type: ignore[attr-defined]
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", clean])
        else:
            subprocess.Popen(["xdg-open", clean])
        return {"ok": True, "opened": clean, "kind": "application"}

    def capture_screen() -> dict[str, Any]:
        import mss
        from PIL import Image

        settings.ensure_dirs()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = settings.screenshots_dir / f"screen_{timestamp}.png"
        with mss.mss() as sct:
            monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            shot = sct.grab(monitor)
            img = Image.frombytes("RGB", shot.size, shot.rgb)
            img.save(out_path, format="PNG")
            thumb = img.copy()
            thumb.thumbnail((1280, 720))
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=80)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return {
            "ok": True,
            "path": str(out_path),
            "width": img.width,
            "height": img.height,
            "_image_attachment": {
                "mime_type": "image/jpeg",
                "data_base64": b64,
            },
        }

    registry.register(
        ToolSpec(
            name="get_system_status",
            description="Get live PC telemetry including CPU usage, RAM, disk space, battery status, OS, and local time.",
            category="system",
            risk_level="safe",
            parameters={"type": "object", "properties": {}},
            handler=get_system_status,
        )
    )

    if not os.environ.get("VERCEL"):
        registry.register(
            ToolSpec(
                name="list_directory",
                description="List files and subdirectories in a local folder.",
                category="system",
                risk_level="safe",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Directory path (defaults to workspace root)."},
                    },
                },
                handler=list_directory,
            )
        )

        registry.register(
            ToolSpec(
                name="read_text_file",
                description="Read the contents of a local text file.",
                category="system",
                risk_level="safe",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file to read."},
                        "max_chars": {"type": "integer", "description": "Maximum characters to return (default 12000)."},
                    },
                    "required": ["path"],
                },
                handler=read_text_file,
            )
        )

        registry.register(
            ToolSpec(
                name="write_text_file",
                description="Create, overwrite, or append to a local text file.",
                category="system",
                risk_level="mutating",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Destination file path."},
                        "content": {"type": "string", "description": "Text content to write."},
                        "append": {"type": "boolean", "description": "Append instead of overwriting."},
                    },
                    "required": ["path", "content"],
                },
                handler=write_text_file,
            )
        )

        registry.register(
            ToolSpec(
                name="run_shell_command",
                description="Execute a shell command on the user's machine (PowerShell on Windows).",
                category="system",
                risk_level="privileged",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Command string to execute."},
                        "timeout_seconds": {"type": "integer", "description": "Execution timeout in seconds (max 60)."},
                    },
                    "required": ["command"],
                },
                handler=run_shell_command,
            )
        )

        registry.register(
            ToolSpec(
                name="open_application_or_url",
                description="Open an application, local file, or web URL on the user's computer.",
                category="system",
                risk_level="mutating",
                parameters={
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": "URL (https://...) or application/file path."},
                    },
                    "required": ["target"],
                },
                handler=open_application_or_url,
            )
        )

        registry.register(
            ToolSpec(
                name="capture_screen",
                description="Take a screenshot of the user's current primary screen so you can see and analyze what is displayed.",
                category="vision",
                risk_level="safe",
                parameters={"type": "object", "properties": {}},
                handler=capture_screen,
            )
        )

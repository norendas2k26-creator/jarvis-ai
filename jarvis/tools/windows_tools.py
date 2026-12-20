"""Common Windows utilities: app launcher, media/volume controls, clipboard, and process inspection."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path
from typing import Any

import psutil

from jarvis.tools.registry import ToolRegistry, ToolSpec

# Curated map of common Windows apps and URI schemes
WINDOWS_APPS: dict[str, list[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "calc": ["calc.exe"],
    "paint": ["mspaint.exe"],
    "explorer": ["explorer.exe"],
    "file explorer": ["explorer.exe"],
    "task manager": ["taskmgr.exe"],
    "taskmgr": ["taskmgr.exe"],
    "cmd": ["cmd.exe"],
    "powershell": ["powershell.exe"],
    "terminal": ["wt.exe"],
    "windows terminal": ["wt.exe"],
    "snipping tool": ["snippingtool.exe"],
    "control panel": ["control.exe"],
    "settings": ["cmd.exe", "/c", "start", "", "ms-settings:"],
    "clock": ["cmd.exe", "/c", "start", "", "ms-clock:"],
    "camera": ["cmd.exe", "/c", "start", "", "microsoft.windows.camera:"],
    "edge": ["cmd.exe", "/c", "start", "", "msedge"],
    "chrome": ["cmd.exe", "/c", "start", "", "chrome"],
    "vscode": ["cmd.exe", "/c", "start", "", "code"],
    "vs code": ["cmd.exe", "/c", "start", "", "code"],
    "spotify": ["cmd.exe", "/c", "start", "", "spotify:"],
    "discord": ["cmd.exe", "/c", "start", "", "discord:"],
}

SPECIAL_FOLDERS: dict[str, str] = {
    "desktop": "Desktop",
    "documents": "Documents",
    "downloads": "Downloads",
    "pictures": "Pictures",
    "music": "Music",
    "videos": "Videos",
}

MEDIA_VIRTUAL_KEYS: dict[str, int] = {
    "mute_toggle": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
    "next_track": 0xB0,
    "prev_track": 0xB1,
    "stop": 0xB2,
    "play_pause": 0xB3,
}


def _send_virtual_key(vk_code: int, repeat: int = 1) -> None:
    if os.name != "nt":
        raise RuntimeError("Media key simulation is only supported on Windows.")
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    keyeventf_keyup = 0x0002
    for _ in range(max(1, min(10, repeat))):
        user32.keybd_event(vk_code, 0, 0, 0)
        user32.keybd_event(vk_code, 0, keyeventf_keyup, 0)


def register_windows_tools(registry: ToolRegistry) -> None:
    """Register common Windows productivity, media, clipboard, and app tools."""

    def launch_windows_app(app_name: str) -> dict[str, Any]:
        if os.name != "nt":
            return {"ok": False, "error": "launch_windows_app is only available on Windows."}

        key = app_name.strip().lower()
        if key in SPECIAL_FOLDERS:
            folder_path = Path.home() / SPECIAL_FOLDERS[key]
            subprocess.Popen(["explorer.exe", str(folder_path)])
            return {"ok": True, "launched": key, "path": str(folder_path)}

        cmd = WINDOWS_APPS.get(key)
        if cmd is None:
            supported = sorted(list(WINDOWS_APPS.keys()) + list(SPECIAL_FOLDERS.keys()))
            return {
                "ok": False,
                "error": f"Unknown app '{app_name}'. Supported apps/folders: {', '.join(supported)}",
            }

        subprocess.Popen(cmd)
        return {"ok": True, "launched": key}

    def media_control(action: str, steps: int = 2) -> dict[str, Any]:
        act = action.strip().lower()
        vk = MEDIA_VIRTUAL_KEYS.get(act)
        if vk is None:
            return {
                "ok": False,
                "error": f"Unsupported action '{action}'. Use: {', '.join(MEDIA_VIRTUAL_KEYS.keys())}",
            }
        repeat = steps if act in {"volume_up", "volume_down"} else 1
        _send_virtual_key(vk, repeat=repeat)
        return {"ok": True, "action": act, "steps": repeat}

    def clipboard_tool(action: str, text: str = "") -> dict[str, Any]:
        if os.name != "nt":
            return {"ok": False, "error": "clipboard_tool is currently implemented for Windows."}
        act = action.strip().lower()
        if act == "read":
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "Get-Clipboard"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return {"ok": proc.returncode == 0, "text": proc.stdout.rstrip("\r\n")}
        if act == "write":
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "$input | Out-String -Stream | Set-Clipboard",
                ],
                input=text,
                capture_output=True,
                text=True,
                timeout=5,
            )
            return {"ok": proc.returncode == 0, "chars_copied": len(text)}
        return {"ok": False, "error": "Unsupported action. Use 'read' or 'write'."}

    def list_running_apps(limit: int = 20) -> dict[str, Any]:
        procs: list[dict[str, Any]] = []
        for p in psutil.process_iter(["pid", "name", "memory_info"]):
            try:
                info = p.info
                mem_mb = round((info["memory_info"].rss if info.get("memory_info") else 0) / (1024 * 1024), 1)
                procs.append({"pid": info["pid"], "name": info["name"], "memory_mb": mem_mb})
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        procs.sort(key=lambda x: x["memory_mb"], reverse=True)
        return {"ok": True, "processes": procs[: max(1, min(50, int(limit)))]}

    def lock_workstation() -> dict[str, Any]:
        if os.name != "nt":
            return {"ok": False, "error": "lock_workstation is only supported on Windows."}
        ok = bool(ctypes.windll.user32.LockWorkStation())  # type: ignore[attr-defined]
        return {"ok": ok}

    registry.register(
        ToolSpec(
            name="launch_windows_app",
            description=(
                "Launch a common Windows application or folder: notepad, calculator, paint, explorer, "
                "task manager, settings, control panel, terminal, powershell, cmd, snipping tool, "
                "edge, chrome, vscode, spotify, discord, clock, camera, desktop, documents, downloads, "
                "pictures, music, or videos."
            ),
            category="windows",
            risk_level="safe",
            parameters={
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": "Name of the Windows app or folder to open.",
                    },
                },
                "required": ["app_name"],
            },
            handler=launch_windows_app,
        )
    )

    registry.register(
        ToolSpec(
            name="media_control",
            description="Control Windows audio volume and media playback (play/pause, next, previous, mute, volume up/down).",
            category="windows",
            risk_level="safe",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(MEDIA_VIRTUAL_KEYS.keys()),
                        "description": "Media or volume action.",
                    },
                    "steps": {
                        "type": "integer",
                        "description": "Number of volume steps for volume_up/volume_down (default 2).",
                    },
                },
                "required": ["action"],
            },
            handler=media_control,
        )
    )

    registry.register(
        ToolSpec(
            name="clipboard_tool",
            description="Read from or write text to the Windows clipboard.",
            category="windows",
            risk_level="safe",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["read", "write"]},
                    "text": {"type": "string", "description": "Text to copy when action is 'write'."},
                },
                "required": ["action"],
            },
            handler=clipboard_tool,
        )
    )

    registry.register(
        ToolSpec(
            name="list_running_apps",
            description="List top running Windows processes sorted by memory usage.",
            category="windows",
            risk_level="safe",
            parameters={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Max processes to return (default 20)."},
                },
            },
            handler=list_running_apps,
        )
    )

    registry.register(
        ToolSpec(
            name="lock_workstation",
            description="Lock the Windows computer screen.",
            category="windows",
            risk_level="mutating",
            parameters={"type": "object", "properties": {}},
            handler=lock_workstation,
        )
    )

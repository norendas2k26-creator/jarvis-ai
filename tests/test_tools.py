"""Tests for JARVIS tool registry, safety policy, and system/web tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.config import Settings
from jarvis.memory import MemoryStore
from jarvis.tools import (
    register_memory_tools,
    register_system_tools,
    register_web_tools,
    register_windows_tools,
)
from jarvis.tools.registry import ToolRegistry
from jarvis.tools.web_tools import _extract_youtube_watch_url


def _make_settings(tmp_path: Path, safety_mode: str = "ask") -> Settings:
    return Settings(
        GEMINI_API_KEY="test-key",
        JARVIS_SAFETY_MODE=safety_mode,
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_WORKSPACE_ROOT=tmp_path,
    )


async def test_safety_modes_and_file_tools(tmp_path: Path) -> None:
    settings_safe = _make_settings(tmp_path, safety_mode="safe_only")
    reg_safe = ToolRegistry(settings_safe)
    register_system_tools(reg_safe, settings_safe)

    assert reg_safe.is_blocked("run_shell_command") is True
    assert reg_safe.is_blocked("write_text_file") is True
    assert reg_safe.is_blocked("get_system_status") is False

    res_blocked = await reg_safe.execute("write_text_file", {"path": "a.txt", "content": "hi"})
    assert res_blocked["ok"] is False

    settings_auto = _make_settings(tmp_path, safety_mode="auto")
    reg_auto = ToolRegistry(settings_auto)
    register_system_tools(reg_auto, settings_auto)
    assert reg_auto.requires_confirmation("write_text_file") is False

    w_res = await reg_auto.execute("write_text_file", {"path": "notes/hello.txt", "content": "Hello JARVIS"})
    assert w_res["ok"] is True

    r_res = await reg_auto.execute("read_text_file", {"path": "notes/hello.txt"})
    assert r_res["ok"] is True
    assert r_res["content"] == "Hello JARVIS"

    ls_res = await reg_auto.execute("list_directory", {"path": "notes"})
    assert ls_res["ok"] is True
    assert any(e["name"] == "hello.txt" for e in ls_res["entries"])

    sys_res = await reg_auto.execute("get_system_status", {})
    assert sys_res["ok"] is True
    assert sys_res["cpu_cores"] >= 1


async def test_memory_tools_roundtrip(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings.db_path)
    reg = ToolRegistry(settings)
    register_memory_tools(reg, store)
    try:
        r1 = await reg.execute(
            "remember_fact",
            {"content": "User lives in Bengaluru.", "category": "fact", "importance": 4},
        )
        assert r1["ok"] is True

        r2 = await reg.execute("recall_memories", {"query": "Bengaluru"})
        assert r2["ok"] is True
        assert r2["count"] == 1

        t1 = await reg.execute("manage_tasks", {"action": "add", "title": "Buy coffee", "priority": "high"})
        assert t1["ok"] is True
        tid = t1["task"]["id"]

        t2 = await reg.execute("manage_tasks", {"action": "update", "task_id": tid, "status": "done"})
        assert t2["ok"] is True
        assert t2["task"]["status"] == "done"
    finally:
        store.close()


async def test_fetch_webpage_validation(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    reg = ToolRegistry(settings)
    register_web_tools(reg)

    bad = await reg.execute("fetch_webpage", {"url": "file:///etc/passwd"})
    assert bad["ok"] is False


async def test_youtube_extract_and_windows_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _extract_youtube_watch_url('..."videoId":"dQw4w9WgXcQ"...') == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert _extract_youtube_watch_url("no video id here") is None

    settings = _make_settings(tmp_path, safety_mode="ask")
    reg = ToolRegistry(settings)
    register_web_tools(reg)
    register_windows_tools(reg)

    # play_youtube is safe in ask mode and works without opening browser when open_browser=False
    yt_empty = await reg.execute("play_youtube", {"query": "   ", "open_browser": False})
    assert yt_empty["ok"] is False

    # Unknown app is rejected cleanly
    bad_app = await reg.execute("launch_windows_app", {"app_name": "nonexistent_malware_bin"})
    assert bad_app["ok"] is False

    # list_running_apps returns processes
    procs = await reg.execute("list_running_apps", {"limit": 5})
    assert procs["ok"] is True
    assert len(procs["processes"]) >= 1

    # media_control rejects invalid action & succeeds with mocked key dispatch
    bad_media = await reg.execute("media_control", {"action": "explode"})
    assert bad_media["ok"] is False
    sent_keys: list[tuple[int, int]] = []
    monkeypatch.setattr("jarvis.tools.windows_tools._send_virtual_key", lambda vk, repeat=1: sent_keys.append((vk, repeat)))
    ok_media = await reg.execute("media_control", {"action": "volume_up", "steps": 3})
    assert ok_media["ok"] is True
    assert sent_keys == [(0xAF, 3)]

    # lock_workstation requires confirmation in 'ask' mode
    assert reg.requires_confirmation("lock_workstation") is True
    assert reg.requires_confirmation("launch_windows_app") is False


async def test_open_mobile_app_deep_links(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, safety_mode="ask")
    reg = ToolRegistry(settings)
    register_web_tools(reg)

    assert reg.requires_confirmation("open_mobile_app") is False

    sp = await reg.execute("open_mobile_app", {"app_or_url": "spotify", "query": "lofi"})
    assert sp["ok"] is True
    assert sp["_client_action"]["android_url"].startswith("intent://open.spotify.com/search/lofi")
    assert "package=com.spotify.music" in sp["_client_action"]["android_url"]
    assert sp["_client_action"]["fallback_url"] == "https://open.spotify.com/search/lofi"

    mp = await reg.execute("open_mobile_app", {"app_or_url": "maps", "query": "Bengaluru"})
    assert mp["ok"] is True
    assert "package=com.google.android.apps.maps" in mp["_client_action"]["android_url"]

    wa = await reg.execute("open_mobile_app", {"app_or_url": "whatsapp", "query": "hi"})
    assert wa["ok"] is True
    assert "package=com.whatsapp" in wa["_client_action"]["android_url"]

    unknown = await reg.execute("open_mobile_app", {"app_or_url": "unknown app name"})
    assert unknown["ok"] is False

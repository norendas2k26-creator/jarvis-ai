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
        assert t2["task"]["priority"] == "high"
    finally:
        store.close()


async def test_sync_tool_runs_in_worker_thread_and_vercel_hides_local_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from jarvis.tools.registry import ToolSpec

    settings = _make_settings(tmp_path)
    reg = ToolRegistry(settings)
    caller_thread = threading.get_ident()
    tool_threads: list[int] = []

    def sync_probe() -> dict[str, int]:
        tid = threading.get_ident()
        tool_threads.append(tid)
        return {"ok": True, "thread_id": tid}

    reg.register(
        ToolSpec(
            name="sync_probe",
            description="Probe execution thread.",
            parameters={"type": "object", "properties": {}},
            handler=sync_probe,
        )
    )
    res = await reg.execute("sync_probe", {})
    assert res["ok"] is True
    assert tool_threads == [res["thread_id"]]
    assert res["thread_id"] != caller_thread

    monkeypatch.setenv("VERCEL", "1")
    vercel_reg = ToolRegistry(settings)
    register_system_tools(vercel_reg, settings)
    registered = {spec.name for spec in vercel_reg.list_specs()}
    assert "get_system_status" in registered
    for hidden in {
        "list_directory",
        "read_text_file",
        "write_text_file",
        "run_shell_command",
        "open_application_or_url",
        "capture_screen",
    }:
        assert hidden not in registered


async def test_fetch_webpage_validation(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    reg = ToolRegistry(settings)
    register_web_tools(reg)

    bad = await reg.execute("fetch_webpage", {"url": "file:///etc/passwd"})
    assert bad["ok"] is False

    for ssrf_url in (
        "http://127.0.0.1:8000/api/health",
        "http://localhost:8000/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/",
        "http://[::1]:8000/",
    ):
        blocked = await reg.execute("fetch_webpage", {"url": ssrf_url})
        assert blocked["ok"] is False, f"Expected SSRF block for {ssrf_url}"


async def test_workspace_path_traversal_and_destructive_tool_policy(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    secret = tmp_path / "outside_secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    settings = Settings(
        GEMINI_API_KEY="test-key",
        JARVIS_SAFETY_MODE="ask",
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_WORKSPACE_ROOT=workspace,
    )
    store = MemoryStore(settings.db_path)
    reg = ToolRegistry(settings)
    register_system_tools(reg, settings)
    register_memory_tools(reg, store)
    try:
        assert (await reg.execute("read_text_file", {"path": "../outside_secret.txt"}))["ok"] is False
        assert (await reg.execute("read_text_file", {"path": str(secret)}))["ok"] is False
        assert (await reg.execute("list_directory", {"path": ".."}))["ok"] is False
        assert (await reg.execute("write_text_file", {"path": "../evil.txt", "content": "x"}))["ok"] is False
        assert not (tmp_path / "evil.txt").exists()

        assert reg.requires_confirmation("forget_memory", {"memory_id": 1}) is True
        assert reg.requires_confirmation("manage_tasks", {"action": "delete", "task_id": 1}) is True
        assert reg.requires_confirmation("manage_tasks", {"action": "add", "title": "Buy milk"}) is False

        safe_settings = Settings(
            GEMINI_API_KEY="test-key",
            JARVIS_SAFETY_MODE="safe_only",
            JARVIS_DATA_DIR=tmp_path / "data",
            JARVIS_WORKSPACE_ROOT=workspace,
        )
        safe_reg = ToolRegistry(safe_settings)
        register_memory_tools(safe_reg, store)
        assert safe_reg.is_blocked("forget_memory", {"memory_id": 1}) is True
        assert safe_reg.is_blocked("manage_tasks", {"action": "delete", "task_id": 1}) is True
        assert safe_reg.is_blocked("manage_tasks", {"action": "list"}) is False
    finally:
        store.close()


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

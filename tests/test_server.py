"""Tests for the FastAPI REST and WebSocket endpoints."""

from __future__ import annotations

import base64
import io
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from google.genai.errors import ServerError

from jarvis.config import Settings
from jarvis.server import create_app


class _FakeModels:
    def generate_content(self, model: str, contents: Any, config: Any) -> Any:
        part = SimpleNamespace(function_call=None, text="All systems nominal.")
        content = SimpleNamespace(role="model", parts=[part])
        return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text="All systems nominal.")


class _FakeClient:
    def __init__(self) -> None:
        self.models = _FakeModels()


def test_rest_and_websocket_flow(tmp_path: Path) -> None:
    settings = Settings(
        GEMINI_API_KEY="fake-key",
        JARVIS_SAFETY_MODE="ask",
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_WORKSPACE_ROOT=tmp_path,
    )
    app = create_app(settings=settings, gemini_client=_FakeClient())
    try:
        with TestClient(app) as client:
            assert client.get("/").status_code == 200
            health = client.get("/api/health").json()
            assert health["ok"] is True
            assert health["gemini_configured"] is True

            sys_info = client.get("/api/system").json()
            assert sys_info["ok"] is True

            mem_res = client.post(
                "/api/memories",
                json={"content": "User builds AI tools", "category": "fact", "importance": 4},
            )
            assert mem_res.status_code == 200
            mem_id = mem_res.json()["memory"]["id"]

            list_mem = client.get("/api/memories").json()
            assert len(list_mem["memories"]) == 1

            task_res = client.post("/api/tasks", json={"title": "Test HUD", "priority": "high"})
            assert task_res.status_code == 200
            task_id = task_res.json()["task"]["id"]

            patch_res = client.patch(f"/api/tasks/{task_id}", json={"status": "done"})
            assert patch_res.status_code == 200
            assert patch_res.json()["task"]["status"] == "done"

            with client.websocket_connect("/ws/agent") as ws:
                first = ws.receive_json()
                assert first["type"] == "status"
                ws.send_json({"type": "user_message", "text": "Status report"})
                seen_reply = False
                for _ in range(10):
                    ev = ws.receive_json()
                    if ev["type"] == "assistant_message":
                        assert ev["text"] == "All systems nominal."
                        seen_reply = True
                        break
                assert seen_reply is True

            assert client.delete(f"/api/memories/{mem_id}").status_code == 200
            assert client.delete(f"/api/tasks/{task_id}").status_code == 200

            # Silent / tiny payload is filtered out before calling Gemini
            tx_silent = client.post(
                "/api/transcribe",
                json={
                    "audio_base64": base64.b64encode(b"RIFFtestwav").decode("ascii"),
                    "mime_type": "audio/wav",
                },
            )
            assert tx_silent.status_code == 200
            assert tx_silent.json()["text"] == ""

            # Valid non-silent 0.3s 16kHz mono WAV reaches Gemini and returns transcript
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(struct.pack("<" + "h" * 4800, *([1500, -1500] * 2400)))
            tx_res = client.post(
                "/api/transcribe",
                json={
                    "audio_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
                    "mime_type": "audio/wav",
                },
            )
            assert tx_res.status_code == 200
            assert tx_res.json()["text"] == "All systems nominal."

            chat_res = client.post(
                "/api/chat",
                json={"text": "Hello over HTTP", "session_id": "mobile"},
            )
            assert chat_res.status_code == 200
            assert chat_res.json()["ok"] is True
            assert chat_res.json()["text"] == "All systems nominal."
    finally:
        app.state.memory.close()


def test_chat_returns_json_error_on_gemini_503(tmp_path: Path, monkeypatch: Any) -> None:
    async def _fast_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("jarvis.agent.asyncio.sleep", _fast_sleep)

    class _Always503Models:
        def generate_content(self, model: str, contents: Any, config: Any) -> Any:
            raise ServerError(
                503,
                {"error": {"code": 503, "message": "High demand", "status": "UNAVAILABLE"}},
            )

    settings = Settings(
        GEMINI_API_KEY="fake-key",
        JARVIS_SAFETY_MODE="ask",
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_WORKSPACE_ROOT=tmp_path,
    )
    app = create_app(settings=settings, gemini_client=SimpleNamespace(models=_Always503Models()))
    try:
        with TestClient(app) as client:
            res = client.post("/api/chat", json={"text": "Hello", "session_id": "err-session"})
            assert res.status_code == 503
            body = res.json()
            assert "503 UNAVAILABLE" in body["detail"]
            history = client.get("/api/history?session_id=err-session").json()
            assert history["messages"] == []
    finally:
        app.state.memory.close()


def test_pwa_assets_and_client_actions_in_chat(tmp_path: Path) -> None:
    class _ToolCallingModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, model: str, contents: Any, config: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                fc = SimpleNamespace(
                    id="call-app-1",
                    name="open_mobile_app",
                    args={"app_or_url": "youtube", "query": "jazz"},
                )
                part = SimpleNamespace(function_call=fc, text=None)
                return SimpleNamespace(
                    candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[part]))],
                    text="",
                )
            part = SimpleNamespace(function_call=None, text="Opening YouTube for jazz.")
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[part]))],
                text="Opening YouTube for jazz.",
            )

    settings = Settings(
        GEMINI_API_KEY="fake-key",
        JARVIS_SAFETY_MODE="ask",
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_WORKSPACE_ROOT=tmp_path,
    )
    app = create_app(settings=settings, gemini_client=SimpleNamespace(models=_ToolCallingModels()))
    try:
        with TestClient(app) as client:
            sw = client.get("/sw.js")
            assert sw.status_code == 200
            assert "javascript" in sw.headers["content-type"]

            manifest = client.get("/static/manifest.json").json()
            assert manifest["display"] == "standalone"
            assert any(ic.get("sizes") == "192x192" for ic in manifest["icons"])
            assert any(ic.get("sizes") == "512x512" for ic in manifest["icons"])

            assert client.get("/static/icon-192.png").status_code == 200
            assert client.get("/static/icon-512.png").status_code == 200

            chat_res = client.post("/api/chat", json={"text": "Open YouTube and search jazz"})
            assert chat_res.status_code == 200
            body = chat_res.json()
            assert body["ok"] is True
            assert len(body["client_actions"]) == 1
            action = body["client_actions"][0]
            assert action["type"] == "open_url"
            assert "com.google.android.youtube" in action["android_url"]
    finally:
        app.state.memory.close()


def test_api_token_auth_and_ws_origin_check(tmp_path: Path) -> None:
    from starlette.websockets import WebSocketDisconnect

    settings = Settings(
        GEMINI_API_KEY="fake-key",
        JARVIS_API_TOKEN="super-secret-token",
        JARVIS_SAFETY_MODE="ask",
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_WORKSPACE_ROOT=tmp_path,
    )
    app = create_app(settings=settings, gemini_client=_FakeClient())
    try:
        with TestClient(app) as client:
            health = client.get("/api/health").json()
            assert health == {"ok": True, "auth_required": True}

            assert client.get("/api/memories").status_code == 401
            assert client.get("/api/memories", headers={"Authorization": "Bearer wrong"}).status_code == 401
            assert (
                client.get(
                    "/api/memories",
                    headers={"Authorization": "Bearer super-secret-token"},
                ).status_code
                == 200
            )

            # Disallowed Origin is rejected on WebSocket
            try:
                with client.websocket_connect(
                    "/ws/agent?token=super-secret-token",
                    headers={"Origin": "https://evil.example"},
                ) as ws:
                    ws.receive_json()
                raise AssertionError("Expected cross-origin WebSocket to be closed")
            except WebSocketDisconnect as exc:
                assert exc.code == 1008

            # Valid token & no Origin connects cleanly
            with client.websocket_connect("/ws/agent?token=super-secret-token") as ws:
                first = ws.receive_json()
                assert first["type"] == "status"
    finally:
        app.state.memory.close()

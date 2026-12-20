"""FastAPI server and WebSocket endpoints for the JARVIS HUD dashboard."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google.genai.errors import APIError
from pydantic import BaseModel, Field

from jarvis.agent import JarvisAgent
from jarvis.config import Settings, load_settings
from jarvis.memory import MemoryStore
from jarvis.voice import run_gemini_live_session

STATIC_DIR = Path(__file__).resolve().parent / "static"


class MemoryCreateRequest(BaseModel):
    content: str = Field(..., min_length=1)
    category: str = "fact"
    importance: int = Field(default=3, ge=1, le=5)
    tags: list[str] = Field(default_factory=list)


class TaskCreateRequest(BaseModel):
    title: str = Field(..., min_length=1)
    notes: str = ""
    due_at: str = ""
    priority: str = "normal"


class TaskUpdateRequest(BaseModel):
    status: str | None = None
    title: str | None = None
    notes: str | None = None
    due_at: str | None = None
    priority: str | None = None


class TranscribeRequest(BaseModel):
    audio_base64: str = Field(..., min_length=1)
    mime_type: str = "audio/wav"


class ChatImage(BaseModel):
    mime_type: str = "image/jpeg"
    data_base64: str


class ChatRequest(BaseModel):
    text: str = ""
    session_id: str = "default"
    images: list[ChatImage] = Field(default_factory=list)


def create_app(
    settings: Settings | None = None,
    gemini_client: Any | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or load_settings()
    cfg.ensure_dirs()
    memory = MemoryStore(cfg.db_path)
    agent = JarvisAgent(settings=cfg, memory=memory, client=gemini_client)

    app = FastAPI(title="JARVIS Personal AI Agent", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = cfg
    app.state.memory = memory
    app.state.agent = agent

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "detail": f"Internal server error: {exc}"},
        )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/sw.js")
    async def service_worker() -> FileResponse:
        return FileResponse(STATIC_DIR / "sw.js", media_type="application/javascript")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        has_key = bool(cfg.gemini_api_key and cfg.gemini_api_key != "your_gemini_api_key_here")
        active_model = (
            cfg.jarvis_alt_llm_model
            if (cfg.jarvis_llm_provider == "alt" and agent._has_alt_llm())
            else cfg.jarvis_model
        )
        return {
            "ok": True,
            "model": active_model,
            "live_model": cfg.jarvis_live_model,
            "wake_word": cfg.jarvis_wake_word,
            "safety_mode": cfg.jarvis_safety_mode,
            "gemini_configured": has_key,
            "alt_llm_configured": agent._has_alt_llm(),
            "deployment": "vercel" if os.environ.get("VERCEL") else "local",
        }

    @app.get("/api/system")
    async def system_telemetry() -> dict[str, Any]:
        return await agent.registry.execute("get_system_status", {})

    @app.get("/api/memories")
    async def list_memories(query: str = "", limit: int = 50) -> dict[str, Any]:
        if query.strip():
            q_emb = agent.embed_text(query)
            items = memory.recall_memories(query=query, limit=limit, query_embedding=q_emb)
        else:
            items = memory.list_memories(limit=limit)
        return {"memories": [m.to_dict() for m in items]}

    @app.post("/api/memories")
    async def create_memory(body: MemoryCreateRequest) -> dict[str, Any]:
        emb = agent.embed_text(body.content)
        item = memory.add_memory(
            content=body.content,
            category=body.category,
            importance=body.importance,
            tags=body.tags,
            embedding=emb,
        )
        return {"memory": item.to_dict()}

    @app.delete("/api/memories/{memory_id}")
    async def delete_memory(memory_id: int) -> dict[str, Any]:
        ok = memory.delete_memory(memory_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Memory not found")
        return {"ok": True}

    @app.get("/api/tasks")
    async def list_tasks(status: str = "") -> dict[str, Any]:
        tasks = memory.list_tasks(status=status or None)
        return {"tasks": [t.to_dict() for t in tasks]}

    @app.post("/api/tasks")
    async def create_task(body: TaskCreateRequest) -> dict[str, Any]:
        task = memory.add_task(
            title=body.title,
            notes=body.notes,
            due_at=body.due_at,
            priority=body.priority,
        )
        return {"task": task.to_dict()}

    @app.patch("/api/tasks/{task_id}")
    async def update_task(task_id: int, body: TaskUpdateRequest) -> dict[str, Any]:
        updated = memory.update_task(
            task_id=task_id,
            status=body.status,
            title=body.title,
            notes=body.notes,
            due_at=body.due_at,
            priority=body.priority,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Task not found")
        return {"task": updated.to_dict()}

    @app.delete("/api/tasks/{task_id}")
    async def delete_task(task_id: int) -> dict[str, Any]:
        ok = memory.delete_task(task_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Task not found")
        return {"ok": True}

    @app.get("/api/history")
    async def get_history(session_id: str = "default", limit: int = 40) -> dict[str, Any]:
        msgs = memory.get_recent_messages(session_id=session_id, limit=limit)
        return {"messages": [m.to_dict() for m in msgs]}

    @app.post("/api/history/clear")
    async def clear_history(session_id: str = "default") -> dict[str, Any]:
        deleted = memory.clear_messages(session_id=session_id)
        return {"ok": True, "deleted": deleted}

    @app.post("/api/transcribe")
    async def transcribe_audio(body: TranscribeRequest) -> dict[str, Any]:
        try:
            audio_bytes = base64.b64decode(body.audio_base64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}") from exc
        try:
            text = await agent.transcribe_audio(audio_bytes, mime_type=body.mime_type)
        except RuntimeError as exc:
            raise HTTPException(status_code=getattr(exc, "status_code", 400), detail=str(exc)) from exc
        except APIError as exc:
            raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}") from exc
        return {"ok": True, "text": text}

    @app.post("/api/chat")
    async def chat_http(body: ChatRequest) -> dict[str, Any]:
        """Stateless HTTP chat endpoint for Vercel serverless & mobile app clients."""
        images: list[tuple[bytes, str]] = []
        for img in body.images:
            if img.data_base64:
                try:
                    images.append((base64.b64decode(img.data_base64), img.mime_type))
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc

        events: list[dict[str, Any]] = []

        async def collect(ev: dict[str, Any]) -> None:
            events.append(ev)

        async def deny_interactive(_req_id: str, _tool: str, _args: dict[str, Any]) -> bool:
            return False

        try:
            result = await agent.run_turn(
                user_text=body.text,
                session_id=body.session_id,
                images=images or None,
                emit=collect,
                confirm_fn=deny_interactive,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=getattr(exc, "status_code", 400), detail=str(exc)) from exc
        except APIError as exc:
            raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}") from exc
        return {
            "ok": True,
            "text": result["text"],
            "tool_calls": result["tool_calls"],
            "client_actions": result.get("client_actions", []),
            "model": result.get("model", cfg.jarvis_model),
            "events": events,
        }

    @app.websocket("/ws/agent")
    async def ws_agent(websocket: WebSocket) -> None:
        await websocket.accept()
        pending_confirmations: dict[str, asyncio.Future[bool]] = {}
        active_task: asyncio.Task[Any] | None = None

        async def emit(event: dict[str, Any]) -> None:
            await websocket.send_json(event)

        async def confirm_fn(request_id: str, tool_name: str, args: dict[str, Any]) -> bool:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[bool] = loop.create_future()
            pending_confirmations[request_id] = fut
            await websocket.send_json(
                {
                    "type": "confirmation_request",
                    "request_id": request_id,
                    "tool": tool_name,
                    "args": args,
                }
            )
            try:
                return await asyncio.wait_for(fut, timeout=120.0)
            except asyncio.TimeoutError:
                return False
            finally:
                pending_confirmations.pop(request_id, None)

        async def _run_user_turn(payload: dict[str, Any]) -> None:
            text = str(payload.get("text", "")).strip()
            session_id = str(payload.get("session_id", "default"))
            images: list[tuple[bytes, str]] = []
            for img in payload.get("images") or []:
                if isinstance(img, dict) and img.get("data_base64"):
                    images.append(
                        (
                            base64.b64decode(img["data_base64"]),
                            str(img.get("mime_type", "image/jpeg")),
                        )
                    )
            try:
                await agent.run_turn(
                    user_text=text,
                    session_id=session_id,
                    images=images or None,
                    emit=emit,
                    confirm_fn=confirm_fn,
                )
            except Exception as exc:
                await emit({"type": "error", "message": str(exc)})
                await emit({"type": "status", "state": "idle", "detail": "Error encountered"})

        try:
            await emit({"type": "status", "state": "idle", "detail": "JARVIS online"})
            while True:
                raw = await websocket.receive_text()
                payload = json.loads(raw)
                msg_type = payload.get("type")
                if msg_type == "user_message":
                    if active_task and not active_task.done():
                        await emit({"type": "error", "message": "Still processing previous request."})
                        continue
                    active_task = asyncio.create_task(_run_user_turn(payload))
                elif msg_type == "confirmation_response":
                    req_id = str(payload.get("request_id", ""))
                    approved = bool(payload.get("approved", False))
                    fut = pending_confirmations.get(req_id)
                    if fut and not fut.done():
                        fut.set_result(approved)
                elif msg_type == "ping":
                    await emit({"type": "pong"})
        except WebSocketDisconnect:
            if active_task and not active_task.done():
                active_task.cancel()

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await run_gemini_live_session(websocket, agent)

    return app

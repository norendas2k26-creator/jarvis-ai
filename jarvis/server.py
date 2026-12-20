"""FastAPI server and WebSocket endpoints for the JARVIS HUD dashboard."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google.genai.errors import APIError
from pydantic import BaseModel, Field

from jarvis.agent import JarvisAgent
from jarvis.config import Settings, load_settings
from jarvis.memory import MemoryStore
from jarvis.voice import run_gemini_live_session

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
_MAX_WS_MESSAGE_CHARS = 10_000_000
_MAX_IMAGES_PER_TURN = 5


class MemoryCreateRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=2000)
    category: str = Field(default="fact", max_length=50)
    importance: int = Field(default=3, ge=1, le=5)
    tags: list[str] = Field(default_factory=list, max_length=20)


class TaskCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=300)
    notes: str = Field(default="", max_length=2000)
    due_at: str = Field(default="", max_length=100)
    priority: str = Field(default="normal", max_length=20)


class TaskUpdateRequest(BaseModel):
    status: str | None = Field(default=None, max_length=20)
    title: str | None = Field(default=None, max_length=300)
    notes: str | None = Field(default=None, max_length=2000)
    due_at: str | None = Field(default=None, max_length=100)
    priority: str | None = Field(default=None, max_length=20)


class TranscribeRequest(BaseModel):
    audio_base64: str = Field(..., min_length=1, max_length=14_000_000)
    mime_type: str = Field(default="audio/wav", max_length=100)


class ChatImage(BaseModel):
    mime_type: str = Field(default="image/jpeg", max_length=100)
    data_base64: str = Field(..., max_length=7_000_000)


class ChatRequest(BaseModel):
    text: str = Field(default="", max_length=20_000)
    session_id: str = Field(default="default", max_length=128)
    images: list[ChatImage] = Field(default_factory=list, max_length=_MAX_IMAGES_PER_TURN)


def _extract_bearer_token(headers: Any, query_token: str | None = None) -> str:
    auth_header = headers.get("authorization", "")
    if isinstance(auth_header, str) and auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    api_key = headers.get("x-api-key", "")
    if isinstance(api_key, str) and api_key.strip():
        return api_key.strip()
    return (query_token or "").strip()


def create_app(
    settings: Settings | None = None,
    gemini_client: Any | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or load_settings()
    cfg.ensure_dirs()
    memory = MemoryStore(cfg.db_path)
    agent = JarvisAgent(settings=cfg, memory=memory, client=gemini_client)

    api_token = cfg.jarvis_api_token.strip()
    configured_origins = [
        o.strip().rstrip("/").lower()
        for o in cfg.jarvis_cors_origins.split(",")
        if o.strip() and o.strip() != "*"
    ]
    allowed_origins = configured_origins or [
        f"http://127.0.0.1:{cfg.jarvis_port}",
        f"http://localhost:{cfg.jarvis_port}",
    ]

    def _is_authorized(headers: Any, query_token: str | None = None) -> bool:
        if not api_token:
            return True
        provided = _extract_bearer_token(headers, query_token=query_token)
        return hmac.compare_digest(provided, api_token)

    def _is_origin_allowed(websocket: WebSocket) -> bool:
        origin = websocket.headers.get("origin")
        if not origin:
            return True
        norm_origin = origin.strip().rstrip("/").lower()
        if norm_origin in allowed_origins:
            return True
        host = websocket.headers.get("host", "").strip().lower()
        parsed = urlparse(norm_origin)
        return bool(host and parsed.netloc == host and parsed.scheme in {"http", "https"})

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        agent._http_client = httpx.AsyncClient(timeout=60.0)
        try:
            yield
        finally:
            await agent.aclose()
            memory.close()

    app = FastAPI(title="JARVIS Personal AI Agent", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )
    app.state.settings = cfg
    app.state.memory = memory
    app.state.agent = agent

    @app.middleware("http")
    async def api_auth_middleware(request: Request, call_next: Any) -> Any:
        path = request.url.path
        if (
            api_token
            and request.method != "OPTIONS"
            and path.startswith("/api/")
            and path != "/api/health"
            and not _is_authorized(request.headers)
        ):
            return JSONResponse(status_code=401, content={"ok": False, "detail": "Unauthorized"})
        return await call_next(request)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"ok": False, "detail": "Internal server error."},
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
    async def health(request: Request) -> dict[str, Any]:
        base = {
            "ok": True,
            "auth_required": bool(api_token),
        }
        if api_token and not _is_authorized(request.headers):
            return base
        has_key = bool(cfg.gemini_api_key and cfg.gemini_api_key != "your_gemini_api_key_here")
        active_model = (
            cfg.jarvis_alt_llm_model
            if (cfg.jarvis_llm_provider == "alt" and agent._has_alt_llm())
            else cfg.jarvis_model
        )
        return {
            **base,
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
    async def list_memories(query: str = "", limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        if query.strip():
            q_emb = await asyncio.to_thread(agent.embed_text, query)
            items = memory.recall_memories(query=query, limit=limit, query_embedding=q_emb)
        else:
            items = memory.list_memories(limit=limit)
        return {"memories": [m.to_dict() for m in items]}

    @app.post("/api/memories")
    async def create_memory(body: MemoryCreateRequest) -> dict[str, Any]:
        emb = await asyncio.to_thread(agent.embed_text, body.content)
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
    async def get_history(
        session_id: str = Query(default="default", max_length=128),
        limit: int = Query(default=40, ge=1, le=200),
    ) -> dict[str, Any]:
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
                if not img.mime_type.lower().startswith("image/"):
                    raise HTTPException(status_code=400, detail="Only image/* MIME types are allowed.")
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
        if not _is_origin_allowed(websocket) or not _is_authorized(
            websocket.headers,
            query_token=websocket.query_params.get("token"),
        ):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        pending_confirmations: dict[str, asyncio.Future[bool]] = {}
        active_task: asyncio.Task[Any] | None = None

        async def emit(event: dict[str, Any]) -> None:
            try:
                await websocket.send_json(event)
            except Exception:
                pass

        async def confirm_fn(request_id: str, tool_name: str, args: dict[str, Any]) -> bool:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[bool] = loop.create_future()
            pending_confirmations[request_id] = fut
            await emit(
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
            for img in (payload.get("images") or [])[:_MAX_IMAGES_PER_TURN]:
                if isinstance(img, dict) and img.get("data_base64"):
                    mime = str(img.get("mime_type", "image/jpeg"))
                    if not mime.lower().startswith("image/"):
                        await emit({"type": "error", "message": "Only image/* MIME types are allowed."})
                        await emit({"type": "status", "state": "idle", "detail": "Invalid image"})
                        return
                    try:
                        decoded = base64.b64decode(img["data_base64"])
                    except Exception as exc:
                        await emit({"type": "error", "message": f"Invalid base64 image: {exc}"})
                        await emit({"type": "status", "state": "idle", "detail": "Invalid image"})
                        return
                    images.append((decoded, mime))
            try:
                await agent.run_turn(
                    user_text=text,
                    session_id=session_id,
                    images=images or None,
                    emit=emit,
                    confirm_fn=confirm_fn,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await emit({"type": "error", "message": str(exc)})
                await emit({"type": "status", "state": "idle", "detail": "Error encountered"})

        try:
            await emit({"type": "status", "state": "idle", "detail": "JARVIS online"})
            while True:
                raw = await websocket.receive_text()
                if len(raw) > _MAX_WS_MESSAGE_CHARS:
                    await emit({"type": "error", "message": "Message payload too large."})
                    continue
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    await emit({"type": "error", "message": "Invalid JSON message."})
                    continue
                if not isinstance(payload, dict):
                    await emit({"type": "error", "message": "Message payload must be a JSON object."})
                    continue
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
            pass
        finally:
            for fut in pending_confirmations.values():
                if not fut.done():
                    fut.set_result(False)
            pending_confirmations.clear()
            if active_task and not active_task.done():
                active_task.cancel()

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        if not _is_origin_allowed(websocket) or not _is_authorized(
            websocket.headers,
            query_token=websocket.query_params.get("token"),
        ):
            await websocket.close(code=1008)
            return
        await run_gemini_live_session(websocket, agent)

    return app

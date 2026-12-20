"""Core JARVIS agent powered by Google Gemini with tool calling, vision, and memory."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import uuid
from datetime import datetime
from typing import Any, Awaitable, Callable

import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError

from jarvis.config import Settings
from jarvis.memory import MemoryStore
from jarvis.tools import (
    ToolRegistry,
    register_memory_tools,
    register_system_tools,
    register_web_tools,
    register_windows_tools,
)

EventEmitter = Callable[[dict[str, Any]], Awaitable[None]]
ConfirmationCallback = Callable[[str, str, dict[str, Any]], Awaitable[bool]]

logger = logging.getLogger(__name__)
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_FALLBACK_STATUS_CODES = {404, 429, 500, 502, 503, 504}


class GeminiAPIError(RuntimeError):
    """User-facing error raised when the Gemini API request fails."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _format_api_error(exc: APIError) -> GeminiAPIError:
    code = getattr(exc, "code", None) or 502
    if code == 503:
        return GeminiAPIError(
            "Gemini is temporarily overloaded (503 UNAVAILABLE). Please try again in a moment.",
            status_code=503,
        )
    if code == 429:
        return GeminiAPIError(
            "Gemini rate limit reached (429). Please wait a moment and try again.",
            status_code=429,
        )
    msg = getattr(exc, "message", None) or str(exc)
    http_status = code if isinstance(code, int) and 400 <= code < 600 else 502
    return GeminiAPIError(f"Gemini API error ({code}): {msg}", status_code=http_status)


class JarvisAgent:
    """Orchestrates Gemini reasoning, tool execution, safety confirmations, and memory."""

    def __init__(
        self,
        settings: Settings,
        memory: MemoryStore,
        client: Any | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.memory = memory
        self._client = client
        self._http_client = http_client
        self._live_client: Any | None = None
        self.registry = ToolRegistry(settings)
        register_memory_tools(self.registry, self.memory, embed_fn=self.embed_text)
        register_system_tools(self.registry, self.settings)
        register_web_tools(self.registry)
        if os.name == "nt":
            register_windows_tools(self.registry)

    async def aclose(self) -> None:
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    @property
    def client(self) -> Any:
        if self._client is None:
            if not self.settings.gemini_api_key or self.settings.gemini_api_key == "your_gemini_api_key_here":
                raise RuntimeError(
                    "GEMINI_API_KEY is not configured. Add it to your .env file and restart JARVIS."
                )
            self._client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=25000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        return self._client

    @property
    def live_client(self) -> Any:
        """Client configured with v1beta API version required by Gemini Live API."""
        if self._live_client is None:
            if self._client is not None:
                return self._client
            if not self.settings.gemini_api_key or self.settings.gemini_api_key == "your_gemini_api_key_here":
                raise RuntimeError(
                    "GEMINI_API_KEY is not configured. Add it to your .env file and restart JARVIS."
                )
            self._live_client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options={"api_version": "v1beta"},
            )
        return self._live_client

    def embed_text(self, text: str) -> list[float] | None:
        """Compute embedding vector using Gemini when API key is configured."""
        if not text.strip():
            return None
        if not self.settings.gemini_api_key or self.settings.gemini_api_key == "your_gemini_api_key_here":
            return None
        try:
            resp = self.client.models.embed_content(
                model=self.settings.jarvis_embedding_model,
                contents=text,
            )
            embeddings = getattr(resp, "embeddings", None)
            if embeddings and len(embeddings) > 0:
                values = getattr(embeddings[0], "values", None)
                if values:
                    return [float(v) for v in values]
        except Exception as exc:
            logger.warning("Embedding request failed: %s", exc)
            return None
        return None

    def _build_thinking_config(self) -> types.ThinkingConfig:
        level_map = {
            "minimal": types.ThinkingLevel.MINIMAL,
            "low": types.ThinkingLevel.LOW,
            "medium": types.ThinkingLevel.MEDIUM,
            "high": types.ThinkingLevel.HIGH,
            "xhigh": types.ThinkingLevel.XHIGH,
        }
        level = level_map.get(self.settings.jarvis_thinking_level, types.ThinkingLevel.LOW)
        return types.ThinkingConfig(thinking_level=level)

    def build_system_instruction(self, user_query: str = "") -> str:
        """Construct the dynamic JARVIS system prompt with recalled memories and open tasks."""
        memories = []
        if self.memory.has_memories():
            q_emb = (
                self.embed_text(user_query)
                if user_query and self.memory.has_embedded_memories()
                else None
            )
            memories = self.memory.recall_memories(
                user_query or "user preferences profile",
                limit=6,
                query_embedding=q_emb,
                update_access=False,
            )
        tasks = self.memory.list_tasks(status="pending", limit=8)
        in_progress = self.memory.list_tasks(status="in_progress", limit=5)
        active_tasks = [*in_progress, *tasks][:8]

        mem_block = (
            "\n".join(f"- [{m.id}] ({m.category}, imp={m.importance}) {m.content}" for m in memories)
            if memories
            else "- No relevant long-term memories recalled yet."
        )
        task_block = (
            "\n".join(
                f"- [{t.id}] ({t.priority}/{t.status}) {t.title}" + (f" [due: {t.due_at}]" if t.due_at else "")
                for t in active_tasks
            )
            if active_tasks
            else "- No active pending tasks."
        )

        now_str = datetime.now().strftime("%A, %Y-%m-%d %H:%M:%S")
        env_mode = "Cloud / Vercel serverless" if os.environ.get("VERCEL") else "Local workstation"
        tool_names = {spec.name for spec in self.registry.list_specs()}
        guidance = [
            "- Be crisp, intelligent, calm, and subtly witty when appropriate—never verbose fluff.",
            "- When replying to voice or general queries, give direct, clear answers first, then details if helpful.",
            "- Use your tools proactively whenever real-time info, PC telemetry, web search, or memory updates are needed. Never fabricate tool results.",
        ]
        if "capture_screen" in tool_names:
            guidance.append("- You can inspect the user's screen with `capture_screen` when asked what is displayed.")
        if "remember_fact" in tool_names:
            guidance.append("- When the user reveals durable facts, preferences, projects, or contacts, save them with `remember_fact`.")
        if "manage_tasks" in tool_names:
            guidance.append("- When the user asks to track, add, complete, or check to-dos, use `manage_tasks`.")
        if "open_mobile_app" in tool_names or "play_youtube" in tool_names:
            guidance.append(
                "- When the user asks to open a phone app, website, Spotify, YouTube, WhatsApp, or Maps on their device, use `open_mobile_app` (or `play_youtube` for playing videos/music)."
            )
        guidance_block = "\n".join(guidance)
        return (
            "You are JARVIS, a capable, poised, and loyal personal AI assistant.\n"
            f"Current local date & time: {now_str}\n"
            f"Runtime environment: {env_mode}\n"
            f"Workspace root: {self.settings.jarvis_workspace_root}\n"
            f"Safety mode: {self.settings.jarvis_safety_mode}\n\n"
            "Personality & Response Style:\n"
            f"{guidance_block}\n\n"
            f"Recalled Long-Term Memories:\n{mem_block}\n\n"
            f"Active Tasks:\n{task_block}\n"
        )

    def _build_gemini_tools(self) -> list[types.Tool]:
        declarations = [
            types.FunctionDeclaration(
                name=decl["name"],
                description=decl["description"],
                parameters_json_schema=decl["parameters"],
            )
            for decl in self.registry.to_gemini_declarations()
        ]
        return [types.Tool(function_declarations=declarations)]

    def _build_openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": decl["name"],
                    "description": decl["description"],
                    "parameters": decl["parameters"],
                },
            }
            for decl in self.registry.to_gemini_declarations()
        ]

    def _chat_model_candidates(self) -> list[str]:
        extras = [m.strip() for m in self.settings.jarvis_fallback_models.split(",") if m.strip()]
        return list(dict.fromkeys([self.settings.jarvis_model, *extras]))

    def _transcribe_model_candidates(self) -> list[str]:
        extras = [
            m.strip()
            for m in self.settings.jarvis_transcribe_fallback_models.split(",")
            if m.strip()
        ]
        return list(
            dict.fromkeys(
                [
                    self.settings.jarvis_transcribe_model,
                    *extras,
                    self.settings.jarvis_model,
                ]
            )
        )

    def _has_alt_llm(self) -> bool:
        return bool(
            self.settings.jarvis_alt_llm_base_url.strip()
            and self.settings.jarvis_alt_llm_api_key.strip()
        )

    def _history_to_contents(self, session_id: str, limit: int = 16) -> list[types.Content]:
        rows = self.memory.get_recent_messages(session_id=session_id, limit=limit)
        contents: list[types.Content] = []
        for msg in rows:
            if msg.role not in {"user", "assistant"}:
                continue
            role = "model" if msg.role == "assistant" else "user"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg.content)]))
        return contents

    @staticmethod
    def _wav_has_speech(audio_bytes: bytes, min_duration_s: float = 0.2, min_rms: float = 120.0) -> bool:
        import array
        import io
        import math
        import wave

        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                if wf.getsampwidth() != 2 or wf.getframerate() <= 0:
                    return True
                n_frames = wf.getnframes()
                duration = n_frames / float(wf.getframerate())
                if duration < min_duration_s:
                    return False
                raw = wf.readframes(n_frames)
                samples = array.array("h")
                samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
                if not samples:
                    return False
                rms = math.sqrt(sum(s * s for s in samples) / len(samples))
                return rms >= min_rms
        except Exception:
            return len(audio_bytes) > 1024

    async def _generate_content_with_retry(
        self,
        *,
        contents: Any,
        config: types.GenerateContentConfig,
        model: str | None = None,
        max_attempts: int = 2,
    ) -> Any:
        """Call Gemini generate_content with a fast retry on transient 429/5xx errors."""
        target_model = model or self.settings.jarvis_model
        for attempt in range(max_attempts):
            try:
                return await asyncio.to_thread(
                    self.client.models.generate_content,
                    model=target_model,
                    contents=contents,
                    config=config,
                )
            except APIError as exc:
                code = getattr(exc, "code", None)
                if code in _RETRYABLE_STATUS_CODES and attempt < max_attempts - 1:
                    await asyncio.sleep(0.5)
                    continue
                raise _format_api_error(exc) from exc
            except (httpx.HTTPError, TimeoutError, OSError) as exc:
                raise GeminiAPIError(
                    f"Gemini connection/timeout error: {exc}",
                    status_code=503,
                ) from exc

    async def _generate_with_model_fallback(
        self,
        *,
        contents: Any,
        config: types.GenerateContentConfig,
        candidates: list[str],
    ) -> tuple[Any, str]:
        """Try Gemini model candidates in order on 404/429/503 errors."""
        last_exc: GeminiAPIError | None = None
        for idx, candidate_model in enumerate(candidates):
            try:
                resp = await self._generate_content_with_retry(
                    contents=contents,
                    config=config,
                    model=candidate_model,
                )
                return resp, candidate_model
            except GeminiAPIError as exc:
                last_exc = exc
                if exc.status_code in _FALLBACK_STATUS_CODES and idx < len(candidates) - 1:
                    logger.warning(
                        "Gemini model '%s' failed (%s); falling back to '%s'.",
                        candidate_model,
                        exc.status_code,
                        candidates[idx + 1],
                    )
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    async def _execute_tool_call(
        self,
        *,
        call_id: str,
        tool_name: str,
        tool_args: dict[str, Any],
        emit: EventEmitter | None,
        confirm_fn: ConfirmationCallback | None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
        """Run one tool call through safety checks, optional confirmation, and event emission."""

        async def _emit(payload: dict[str, Any]) -> None:
            if emit is not None:
                await emit(payload)

        await _emit({"type": "status", "state": "tool_call", "detail": f"Running {tool_name}..."})
        await _emit({"type": "tool_start", "call_id": call_id, "name": tool_name, "args": tool_args})

        if self.registry.is_blocked(tool_name, tool_args):
            result: dict[str, Any] = {
                "ok": False,
                "error": f"Blocked by safety mode '{self.settings.jarvis_safety_mode}'.",
            }
        elif self.registry.requires_confirmation(tool_name, tool_args):
            await _emit(
                {
                    "type": "status",
                    "state": "awaiting_approval",
                    "detail": f"Approval required for {tool_name}",
                }
            )
            approved = False
            if confirm_fn is not None:
                approved = await confirm_fn(call_id, tool_name, tool_args)
            if approved:
                result = await self.registry.execute(tool_name, tool_args)
            else:
                result = {"ok": False, "error": f"User denied permission to run '{tool_name}'."}
        else:
            result = await self.registry.execute(tool_name, tool_args)

        sanitized_result = dict(result)
        img_att = sanitized_result.pop("_image_attachment", None)
        client_action = sanitized_result.pop("_client_action", None)
        valid_img = img_att if isinstance(img_att, dict) and img_att.get("data_base64") else None
        valid_action = client_action if isinstance(client_action, dict) and client_action.get("url") else None
        if valid_img is not None:
            await _emit(
                {
                    "type": "screen_capture",
                    "mime_type": str(valid_img.get("mime_type", "image/jpeg")),
                    "data_base64": valid_img["data_base64"],
                    "path": sanitized_result.get("path", ""),
                }
            )
        if valid_action is not None:
            await _emit({"type": "client_action", "action": valid_action})

        await _emit(
            {
                "type": "tool_result",
                "call_id": call_id,
                "name": tool_name,
                "result": sanitized_result,
            }
        )
        return sanitized_result, valid_img, valid_action

    async def _run_openai_compat_turn(
        self,
        *,
        cleaned_text: str,
        session_id: str,
        images: list[tuple[bytes, str]] | None,
        system_instruction: str,
        emit: EventEmitter | None,
        confirm_fn: ConfirmationCallback | None,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], bool]:
        """Fallback chat loop using an OpenAI-compatible API (e.g. Groq, OpenRouter, Cerebras)."""
        base_url = self.settings.jarvis_alt_llm_base_url.rstrip("/")
        api_key = self.settings.jarvis_alt_llm_api_key.strip()
        model = self.settings.jarvis_alt_llm_model.strip() or "llama-3.3-70b-versatile"

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_instruction}]
        for msg in self.memory.get_recent_messages(session_id=session_id, limit=16):
            if msg.role in {"user", "assistant"}:
                messages.append({"role": msg.role, "content": msg.content})

        if images:
            content_parts: list[dict[str, Any]] = []
            if cleaned_text:
                content_parts.append({"type": "text", "text": cleaned_text})
            for img_bytes, mime_type in images:
                b64 = base64.b64encode(img_bytes).decode("ascii")
                content_parts.append(
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}}
                )
            messages.append({"role": "user", "content": content_parts})
        else:
            messages.append({"role": "user", "content": cleaned_text})

        tools = self._build_openai_tools()
        executed_tools: list[dict[str, Any]] = []
        client_actions: list[dict[str, Any]] = []
        final_text = ""
        user_persisted = False

        async def _post_chat_loop(http: httpx.AsyncClient) -> None:
            nonlocal final_text, user_persisted
            for _round in range(self.settings.jarvis_max_tool_rounds):
                resp = await http.post(
                    f"{base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "messages": messages,
                        "tools": tools,
                        "temperature": 0.4,
                    },
                )
                if resp.status_code >= 400:
                    raise GeminiAPIError(
                        f"Fallback LLM error ({resp.status_code}): {resp.text[:240]}",
                        status_code=resp.status_code if resp.status_code in {429, 503} else 502,
                    )
                data = resp.json()
                if not user_persisted:
                    self.memory.append_message(
                        role="user",
                        content=cleaned_text or "[Image input]",
                        session_id=session_id,
                    )
                    user_persisted = True

                choice = (data.get("choices") or [{}])[0]
                msg_obj = choice.get("message") or {}
                tool_calls = msg_obj.get("tool_calls") or []
                if not tool_calls:
                    final_text = str(msg_obj.get("content") or "").strip()
                    break

                messages.append(
                    {
                        "role": "assistant",
                        "content": msg_obj.get("content"),
                        "tool_calls": tool_calls,
                    }
                )
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    tool_name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        tool_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        tool_args = {}
                    call_id = str(tc.get("id") or uuid.uuid4())[:8]

                    sanitized_result, _, valid_action = await self._execute_tool_call(
                        call_id=call_id,
                        tool_name=tool_name,
                        tool_args=tool_args,
                        emit=emit,
                        confirm_fn=confirm_fn,
                    )
                    if valid_action is not None:
                        client_actions.append(valid_action)
                    executed_tools.append({"name": tool_name, "args": tool_args, "result": sanitized_result})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": json.dumps(sanitized_result, default=str),
                        }
                    )
            else:
                final_text = (
                    "I reached the maximum number of tool steps for this request. "
                    "Here is what I completed so far."
                )

        if self._http_client is not None:
            await _post_chat_loop(self._http_client)
        else:
            async with httpx.AsyncClient(timeout=60.0) as http:
                await _post_chat_loop(http)

        return final_text, executed_tools, client_actions, user_persisted

    async def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        """Transcribe spoken audio bytes using Gemini multimodal input with free-tier model fallback."""
        if not audio_bytes:
            return ""
        if mime_type == "audio/wav" and not self._wav_has_speech(audio_bytes):
            return ""
        config = types.GenerateContentConfig(
            temperature=0.0,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        )
        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=(
                            "Transcribe ONLY clear human speech in this audio with normal punctuation. "
                            "Do NOT guess or invent words. "
                            "If there is only silence, static, or no intelligible speech, output exactly: [SILENCE]"
                        )
                    ),
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                ],
            )
        ]
        response, _ = await self._generate_with_model_fallback(
            contents=contents,
            config=config,
            candidates=self._transcribe_model_candidates(),
        )
        text = (getattr(response, "text", "") or "").strip()
        if text.upper() in {"[SILENCE]", "SILENCE", "NONE", ""}:
            return ""
        return text

    async def run_turn(
        self,
        user_text: str,
        session_id: str = "default",
        images: list[tuple[bytes, str]] | None = None,
        emit: EventEmitter | None = None,
        confirm_fn: ConfirmationCallback | None = None,
    ) -> dict[str, Any]:
        """Run one user turn through Gemini (with multi-model & alt-LLM fallback) and tool calling."""

        async def _emit(payload: dict[str, Any]) -> None:
            if emit is not None:
                await emit(payload)

        cleaned_text = user_text.strip()
        if not cleaned_text and not images:
            return {"text": "", "tool_calls": []}

        await _emit({"type": "status", "state": "thinking", "detail": "Processing request..."})

        # Build conversation context before storing the current user message so history isn't duplicated
        contents = self._history_to_contents(session_id=session_id, limit=16)

        user_parts: list[types.Part] = []
        if cleaned_text:
            user_parts.append(types.Part.from_text(text=cleaned_text))
        for img_bytes, mime_type in images or []:
            user_parts.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))
        contents.append(types.Content(role="user", parts=user_parts))

        system_instruction = await asyncio.to_thread(self.build_system_instruction, cleaned_text)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=self._build_gemini_tools(),
            temperature=0.4,
            thinking_config=self._build_thinking_config(),
        )

        executed_tools: list[dict[str, Any]] = []
        client_actions: list[dict[str, Any]] = []
        final_text = ""
        user_persisted = False
        candidates_order = self._chat_model_candidates()
        model_used = candidates_order[0]

        if self.settings.jarvis_llm_provider == "alt" and self._has_alt_llm():
            final_text, executed_tools, client_actions, user_persisted = await self._run_openai_compat_turn(
                cleaned_text=cleaned_text,
                session_id=session_id,
                images=images,
                system_instruction=system_instruction,
                emit=emit,
                confirm_fn=confirm_fn,
            )
            model_used = self.settings.jarvis_alt_llm_model
        else:
            try:
                for _round in range(self.settings.jarvis_max_tool_rounds):
                    start_idx = candidates_order.index(model_used) if model_used in candidates_order else 0
                    response, model_used = await self._generate_with_model_fallback(
                        contents=contents,
                        config=config,
                        candidates=candidates_order[start_idx:],
                    )
                    if not user_persisted:
                        self.memory.append_message(
                            role="user",
                            content=cleaned_text or "[Image input]",
                            session_id=session_id,
                        )
                        user_persisted = True

                    candidates = getattr(response, "candidates", None) or []
                    if not candidates or not candidates[0].content:
                        final_text = getattr(response, "text", "") or ""
                        break

                    model_content = candidates[0].content
                    contents.append(model_content)

                    function_calls = [
                        part.function_call
                        for part in (model_content.parts or [])
                        if getattr(part, "function_call", None) is not None
                    ]

                    if not function_calls:
                        text_parts = [
                            part.text
                            for part in (model_content.parts or [])
                            if getattr(part, "text", None)
                        ]
                        final_text = "\n".join(text_parts).strip() or (getattr(response, "text", "") or "").strip()
                        break

                    response_parts: list[types.Part] = []
                    extra_image_parts: list[types.Part] = []

                    for fc in function_calls:
                        tool_name = fc.name
                        tool_args = dict(fc.args or {})
                        call_id = getattr(fc, "id", None) or str(uuid.uuid4())[:8]

                        sanitized_result, valid_img, valid_action = await self._execute_tool_call(
                            call_id=call_id,
                            tool_name=tool_name,
                            tool_args=tool_args,
                            emit=emit,
                            confirm_fn=confirm_fn,
                        )
                        if valid_action is not None:
                            client_actions.append(valid_action)
                        if valid_img is not None:
                            raw_img = base64.b64decode(valid_img["data_base64"])
                            mime = str(valid_img.get("mime_type", "image/jpeg"))
                            extra_image_parts.append(types.Part.from_bytes(data=raw_img, mime_type=mime))

                        executed_tools.append({"name": tool_name, "args": tool_args, "result": sanitized_result})
                        response_parts.append(
                            types.Part.from_function_response(
                                name=tool_name,
                                response={"result": sanitized_result},
                            )
                        )

                    contents.append(types.Content(role="user", parts=response_parts + extra_image_parts))
                else:
                    final_text = (
                        "I reached the maximum number of tool steps for this request. "
                        "Here is what I completed so far."
                    )
            except (GeminiAPIError, RuntimeError) as exc:
                if (
                    self.settings.jarvis_llm_provider != "gemini"
                    and not user_persisted
                    and self._has_alt_llm()
                    and (
                        (isinstance(exc, GeminiAPIError) and exc.status_code in _FALLBACK_STATUS_CODES)
                        or "GEMINI_API_KEY" in str(exc)
                    )
                ):
                    final_text, executed_tools, client_actions, user_persisted = await self._run_openai_compat_turn(
                        cleaned_text=cleaned_text,
                        session_id=session_id,
                        images=images,
                        system_instruction=system_instruction,
                        emit=emit,
                        confirm_fn=confirm_fn,
                    )
                    model_used = self.settings.jarvis_alt_llm_model
                else:
                    raise

        if not final_text:
            final_text = "Done."

        self.memory.append_message(
            role="assistant",
            content=final_text,
            session_id=session_id,
            metadata={"tools": [t["name"] for t in executed_tools], "model": model_used},
        )

        await _emit(
            {
                "type": "assistant_message",
                "text": final_text,
                "tools_used": [t["name"] for t in executed_tools],
            }
        )
        await _emit({"type": "status", "state": "idle", "detail": "Standing by"})
        return {
            "text": final_text,
            "tool_calls": executed_tools,
            "client_actions": client_actions,
            "model": model_used,
            "json_preview": json.dumps(executed_tools[:3], default=str),
        }

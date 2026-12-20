"""Tests for JarvisAgent tool-calling loop and safety confirmation flow."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai.errors import ClientError, ServerError

from jarvis.agent import JarvisAgent
from jarvis.config import Settings
from jarvis.memory import MemoryStore


class _FakeModels:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._responses.pop(0)


class _FakeClient:
    def __init__(self, responses: list[Any]) -> None:
        self.models = _FakeModels(responses)


def _fc_response(name: str, args: dict[str, Any]) -> Any:
    fc = SimpleNamespace(id="call-1", name=name, args=args)
    part = SimpleNamespace(function_call=fc, text=None)
    content = SimpleNamespace(role="model", parts=[part])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text="")


def _text_response(text: str) -> Any:
    part = SimpleNamespace(function_call=None, text=text)
    content = SimpleNamespace(role="model", parts=[part])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=text)


async def test_agent_executes_safe_tool_and_replies(tmp_path: Path) -> None:
    settings = Settings(
        GEMINI_API_KEY="fake-key",
        JARVIS_MODEL="gemini-4-hydrogen",
        JARVIS_FALLBACK_MODELS="gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite",
        JARVIS_SAFETY_MODE="ask",
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_WORKSPACE_ROOT=tmp_path,
    )
    store = MemoryStore(settings.db_path)
    fake_client = _FakeClient(
        [
            _fc_response(
                "remember_fact",
                {"content": "User likes dark mode HUD.", "category": "preference", "importance": 4},
            ),
            _text_response("Noted, sir. I'll remember that you prefer a dark mode HUD."),
        ]
    )
    agent = JarvisAgent(settings=settings, memory=store, client=fake_client)
    events: list[dict[str, Any]] = []

    async def emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    try:
        result = await agent.run_turn("Remember that I like dark mode HUD.", emit=emit)
        assert "dark mode HUD" in result["text"]
        assert len(result["tool_calls"]) == 1
        assert result["tool_calls"][0]["name"] == "remember_fact"
        assert len(store.recall_memories("dark mode")) == 1
        assert any(e["type"] == "assistant_message" for e in events)
    finally:
        store.close()


async def test_agent_asks_confirmation_for_mutating_tool(tmp_path: Path) -> None:
    settings = Settings(
        GEMINI_API_KEY="fake-key",
        JARVIS_MODEL="gemini-4-hydrogen",
        JARVIS_FALLBACK_MODELS="gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite",
        JARVIS_SAFETY_MODE="ask",
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_WORKSPACE_ROOT=tmp_path,
    )
    store = MemoryStore(settings.db_path)
    fake_client = _FakeClient(
        [
            _fc_response("write_text_file", {"path": "secret.txt", "content": "hello"}),
            _text_response("Understood, I did not write the file."),
        ]
    )
    agent = JarvisAgent(settings=settings, memory=store, client=fake_client)
    prompts: list[str] = []

    async def deny_confirm(_req_id: str, tool_name: str, _args: dict[str, Any]) -> bool:
        prompts.append(tool_name)
        return False

    try:
        result = await agent.run_turn("Write secret.txt", confirm_fn=deny_confirm)
        assert prompts == ["write_text_file"]
        assert result["tool_calls"][0]["result"]["ok"] is False
        assert not (tmp_path / "secret.txt").exists()
    finally:
        store.close()


async def test_agent_retries_transient_503_error(tmp_path: Path, monkeypatch: Any) -> None:
    async def _fast_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("jarvis.agent.asyncio.sleep", _fast_sleep)
    settings = Settings(
        GEMINI_API_KEY="fake-key",
        JARVIS_MODEL="gemini-4-hydrogen",
        JARVIS_FALLBACK_MODELS="gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite",
        JARVIS_SAFETY_MODE="ask",
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_WORKSPACE_ROOT=tmp_path,
    )
    store = MemoryStore(settings.db_path)

    class _FlakyModels:
        def __init__(self) -> None:
            self.attempts = 0

        def generate_content(self, model: str, contents: Any, config: Any) -> Any:
            self.attempts += 1
            if self.attempts == 1:
                raise ServerError(503, {"error": {"code": 503, "message": "Overloaded", "status": "UNAVAILABLE"}})
            return _text_response("Recovered cleanly.")

    fake_client = SimpleNamespace(models=_FlakyModels())
    agent = JarvisAgent(settings=settings, memory=store, client=fake_client)
    try:
        result = await agent.run_turn("Ping")
        assert result["text"] == "Recovered cleanly."
        assert fake_client.models.attempts == 2
    finally:
        store.close()


async def test_agent_skips_embedding_when_memory_empty_and_uses_low_thinking(tmp_path: Path) -> None:
    settings = Settings(
        GEMINI_API_KEY="fake-key",
        JARVIS_MODEL="gemini-4-hydrogen",
        JARVIS_FALLBACK_MODELS="gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite",
        JARVIS_SAFETY_MODE="ask",
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_WORKSPACE_ROOT=tmp_path,
    )
    store = MemoryStore(settings.db_path)

    class _CheckingModels:
        def __init__(self) -> None:
            self.embed_calls = 0
            self.configs: list[Any] = []

        def embed_content(self, **_kwargs: Any) -> Any:
            self.embed_calls += 1
            raise AssertionError("embed_content should not be called when memory has no embeddings")

        def generate_content(self, model: str, contents: Any, config: Any) -> Any:
            self.configs.append(config)
            return _text_response("Fast response.")

    models = _CheckingModels()
    agent = JarvisAgent(settings=settings, memory=store, client=SimpleNamespace(models=models))
    try:
        result = await agent.run_turn("Hello")
        assert result["text"] == "Fast response."
        assert models.embed_calls == 0
        assert models.configs[0].thinking_config.thinking_level.value == "LOW"
    finally:
        store.close()


async def test_transcribe_falls_back_on_429(tmp_path: Path, monkeypatch: Any) -> None:
    import io
    import struct
    import wave

    async def _fast_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("jarvis.agent.asyncio.sleep", _fast_sleep)
    settings = Settings(
        GEMINI_API_KEY="fake-key",
        JARVIS_MODEL="gemini-4-hydrogen",
        JARVIS_FALLBACK_MODELS="gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite",
        JARVIS_SAFETY_MODE="ask",
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_WORKSPACE_ROOT=tmp_path,
    )
    store = MemoryStore(settings.db_path)

    class _FallbackModels:
        def __init__(self) -> None:
            self.models_called: list[str] = []

        def generate_content(self, model: str, contents: Any, config: Any) -> Any:
            self.models_called.append(model)
            if model == "gemini-3.5-flash-lite":
                raise ClientError(429, {"error": {"code": 429, "message": "Rate limited", "status": "RESOURCE_EXHAUSTED"}})
            return _text_response("Hello Jarvis.")

    models = _FallbackModels()
    agent = JarvisAgent(settings=settings, memory=store, client=SimpleNamespace(models=models))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<" + "h" * 4800, *([1500, -1500] * 2400)))
    try:
        text = await agent.transcribe_audio(buf.getvalue(), mime_type="audio/wav")
        assert text == "Hello Jarvis."
        assert models.models_called == [
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
        ]
    finally:
        store.close()


async def test_chat_falls_back_across_free_gemini_models_on_429(tmp_path: Path, monkeypatch: Any) -> None:
    async def _fast_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("jarvis.agent.asyncio.sleep", _fast_sleep)
    settings = Settings(
        GEMINI_API_KEY="fake-key",
        JARVIS_MODEL="gemini-4-hydrogen",
        JARVIS_FALLBACK_MODELS="gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite",
        JARVIS_SAFETY_MODE="ask",
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_WORKSPACE_ROOT=tmp_path,
    )
    store = MemoryStore(settings.db_path)

    class _ModelFallback:
        def __init__(self) -> None:
            self.models_called: list[str] = []

        def generate_content(self, model: str, contents: Any, config: Any) -> Any:
            self.models_called.append(model)
            if model == "gemini-4-hydrogen":
                raise ClientError(429, {"error": {"code": 429, "message": "Rate limited", "status": "RESOURCE_EXHAUSTED"}})
            return _text_response(f"Answered by {model}")

    models = _ModelFallback()
    agent = JarvisAgent(settings=settings, memory=store, client=SimpleNamespace(models=models))
    try:
        result = await agent.run_turn("Hello")
        assert result["text"] == "Answered by gemini-3.8-flash"
        assert result["model"] == "gemini-3.8-flash"
        assert models.models_called == [
            "gemini-4-hydrogen",
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
        ]
    finally:
        store.close()


async def test_chat_falls_back_to_alt_openai_compat_llm_when_gemini_exhausted(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    import json

    async def _fast_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("jarvis.agent.asyncio.sleep", _fast_sleep)

    class _FakeHttpResponse:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> dict[str, Any]:
            return self._payload

    posted: list[dict[str, Any]] = []

    class _FakeAsyncClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        async def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> Any:
            posted.append({"url": url, "headers": headers, "json": json})
            if len(posted) == 1:
                return _FakeHttpResponse(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "id": "call_alt_1",
                                            "type": "function",
                                            "function": {
                                                "name": "remember_fact",
                                                "arguments": '{"content": "Prefers Groq fallback", "importance": 4}',
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                )
            return _FakeHttpResponse(
                200,
                {"choices": [{"message": {"role": "assistant", "content": "Saved via fallback LLM."}}]},
            )

    monkeypatch.setattr("jarvis.agent.httpx.AsyncClient", _FakeAsyncClient)

    class _All429Models:
        def generate_content(self, model: str, contents: Any, config: Any) -> Any:
            raise ClientError(429, {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}})

    settings = Settings(
        GEMINI_API_KEY="fake-key",
        JARVIS_SAFETY_MODE="ask",
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_WORKSPACE_ROOT=tmp_path,
        JARVIS_ALT_LLM_BASE_URL="https://api.groq.com/openai/v1",
        JARVIS_ALT_LLM_API_KEY="fake-groq-key",
        JARVIS_ALT_LLM_MODEL="llama-3.3-70b-versatile",
    )
    store = MemoryStore(settings.db_path)
    agent = JarvisAgent(settings=settings, memory=store, client=SimpleNamespace(models=_All429Models()))
    try:
        result = await agent.run_turn("Remember I prefer Groq fallback")
        assert result["text"] == "Saved via fallback LLM."
        assert result["model"] == "llama-3.3-70b-versatile"
        assert len(result["tool_calls"]) == 1
        assert result["tool_calls"][0]["name"] == "remember_fact"
        assert posted[0]["url"] == "https://api.groq.com/openai/v1/chat/completions"
    finally:
        store.close()

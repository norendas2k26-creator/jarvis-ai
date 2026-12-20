"""Real-time Gemini Multimodal Live API bridge for browser voice streaming."""

from __future__ import annotations

import asyncio
import base64
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from google.genai import types

from jarvis.agent import JarvisAgent


async def run_gemini_live_session(websocket: WebSocket, agent: JarvisAgent) -> None:
    """Proxy bidirectional PCM16 audio and tool calls between browser WebSocket and Gemini Live API."""
    await websocket.accept()

    try:
        client = agent.live_client
    except RuntimeError as exc:
        await websocket.send_json({"type": "error", "message": str(exc)})
        await websocket.close(code=1008)
        return

    live_config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=types.Content(
            parts=[types.Part.from_text(text=agent.build_system_instruction("live voice session"))]
        ),
        tools=agent._build_gemini_tools(),
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Fenrir")
            )
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )

    try:
        async with client.aio.live.connect(
            model=agent.settings.jarvis_live_model,
            config=live_config,
        ) as session:
            await websocket.send_json(
                {
                    "type": "live_ready",
                    "model": agent.settings.jarvis_live_model,
                }
            )

            async def _browser_to_gemini() -> None:
                try:
                    while True:
                        msg = await websocket.receive()
                        if msg.get("type") == "websocket.disconnect":
                            break
                        if "bytes" in msg and msg["bytes"] is not None:
                            await session.send_realtime_input(
                                audio=types.Blob(
                                    data=msg["bytes"],
                                    mime_type="audio/pcm;rate=16000",
                                )
                            )
                        elif "text" in msg and msg["text"]:
                            import json

                            payload = json.loads(msg["text"])
                            kind = payload.get("type")
                            if kind == "audio" and payload.get("data"):
                                pcm = base64.b64decode(payload["data"])
                                await session.send_realtime_input(
                                    audio=types.Blob(
                                        data=pcm,
                                        mime_type="audio/pcm;rate=16000",
                                    )
                                )
                            elif kind == "text" and payload.get("text"):
                                await session.send_client_content(
                                    turns=types.Content(
                                        role="user",
                                        parts=[types.Part.from_text(text=str(payload["text"]))],
                                    ),
                                    turn_complete=True,
                                )
                except WebSocketDisconnect:
                    pass

            async def _gemini_to_browser() -> None:
                async for response in session.receive():
                    server_content = getattr(response, "server_content", None)
                    if server_content is not None:
                        if getattr(server_content, "interrupted", False):
                            await websocket.send_json({"type": "interrupted"})
                        in_tx = getattr(server_content, "input_transcription", None)
                        if in_tx and getattr(in_tx, "text", None):
                            await websocket.send_json(
                                {"type": "input_transcript", "text": in_tx.text}
                            )
                        out_tx = getattr(server_content, "output_transcription", None)
                        if out_tx and getattr(out_tx, "text", None):
                            await websocket.send_json(
                                {"type": "output_transcript", "text": out_tx.text}
                            )
                        model_turn = getattr(server_content, "model_turn", None)
                        if model_turn and getattr(model_turn, "parts", None):
                            for part in model_turn.parts:
                                inline = getattr(part, "inline_data", None)
                                if inline and getattr(inline, "data", None):
                                    b64 = base64.b64encode(inline.data).decode("ascii")
                                    await websocket.send_json(
                                        {
                                            "type": "audio",
                                            "mime_type": getattr(inline, "mime_type", "audio/pcm;rate=24000"),
                                            "data": b64,
                                        }
                                    )
                        if getattr(server_content, "turn_complete", False):
                            await websocket.send_json({"type": "turn_complete"})

                    tool_call = getattr(response, "tool_call", None)
                    if tool_call and getattr(tool_call, "function_calls", None):
                        fn_responses: list[types.FunctionResponse] = []
                        for fc in tool_call.function_calls:
                            name = fc.name
                            args = dict(fc.args or {})
                            await websocket.send_json(
                                {"type": "tool_start", "name": name, "args": args}
                            )
                            if agent.registry.is_blocked(name) or agent.registry.requires_confirmation(name):
                                result: dict[str, Any] = {
                                    "ok": False,
                                    "error": (
                                        f"Tool '{name}' requires approval in safety mode "
                                        f"'{agent.settings.jarvis_safety_mode}'."
                                    ),
                                }
                            else:
                                result = await agent.registry.execute(name, args)
                                result.pop("_image_attachment", None)
                            await websocket.send_json(
                                {"type": "tool_result", "name": name, "result": result}
                            )
                            fn_responses.append(
                                types.FunctionResponse(
                                    id=getattr(fc, "id", None),
                                    name=name,
                                    response={"result": result},
                                )
                            )
                        await session.send_tool_response(function_responses=fn_responses)

            t1 = asyncio.create_task(_browser_to_gemini())
            t2 = asyncio.create_task(_gemini_to_browser())
            done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for task in done:
                exc = task.exception()
                if exc and not isinstance(exc, WebSocketDisconnect):
                    raise exc
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "message": f"Live API error: {exc}"})
        except Exception:
            pass

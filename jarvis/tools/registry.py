"""Tool registry and execution policy for JARVIS."""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from jarvis.config import Settings

ToolHandler = Callable[..., dict[str, Any] | Awaitable[dict[str, Any]]]


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    category: str = "general"
    risk_level: str = "safe"  # "safe" | "mutating" | "privileged"
    risk_level_fn: Callable[[dict[str, Any]], str] | None = None


class ToolRegistry:
    """Holds JARVIS tools, enforces safety policy, and dispatches calls."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def effective_risk_level(self, name: str, args: dict[str, Any] | None = None) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return "privileged"
        if spec.risk_level_fn is not None:
            try:
                return spec.risk_level_fn(args or {})
            except Exception:
                return "privileged"
        return spec.risk_level

    def requires_confirmation(self, name: str, args: dict[str, Any] | None = None) -> bool:
        spec = self._tools.get(name)
        if spec is None:
            return False
        if self.settings.jarvis_safety_mode == "auto":
            return False
        return self.effective_risk_level(name, args) in {"mutating", "privileged"}

    def is_blocked(self, name: str, args: dict[str, Any] | None = None) -> bool:
        spec = self._tools.get(name)
        if spec is None:
            return True
        if self.settings.jarvis_safety_mode == "safe_only":
            return self.effective_risk_level(name, args) in {"mutating", "privileged"}
        return False

    def to_gemini_declarations(self) -> list[dict[str, Any]]:
        """Return JSON-serializable FunctionDeclaration dicts for google-genai."""
        declarations: list[dict[str, Any]] = []
        for spec in self._tools.values():
            declarations.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                }
            )
        return declarations

    async def execute(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            return {"ok": False, "error": f"Unknown tool: {name}"}
        if self.is_blocked(name, args):
            return {
                "ok": False,
                "error": f"Tool '{name}' is blocked by safety mode '{self.settings.jarvis_safety_mode}'.",
            }
        try:
            if inspect.iscoroutinefunction(spec.handler):
                result = await spec.handler(**(args or {}))
            else:
                result = await asyncio.to_thread(spec.handler, **(args or {}))
                if inspect.isawaitable(result):
                    result = await result
            return result if isinstance(result, dict) else {"ok": True, "result": result}
        except TypeError as exc:
            return {"ok": False, "error": f"Invalid arguments for '{name}': {exc}"}
        except Exception as exc:
            return {"ok": False, "error": f"Tool '{name}' failed: {exc}"}

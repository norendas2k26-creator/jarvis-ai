"""Memory and task tools exposed to JARVIS."""

from __future__ import annotations

from typing import Any, Callable

from jarvis.memory import MemoryStore
from jarvis.tools.registry import ToolRegistry, ToolSpec


def register_memory_tools(
    registry: ToolRegistry,
    memory: MemoryStore,
    embed_fn: Callable[[str], list[float] | None] | None = None,
) -> None:
    """Register persistent memory and task management tools."""

    def remember_fact(
        content: str,
        category: str = "fact",
        importance: int = 3,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        embedding = embed_fn(content) if embed_fn else None
        item = memory.add_memory(
            content=content,
            category=category,
            importance=importance,
            tags=tags,
            embedding=embedding,
        )
        return {"ok": True, "memory": item.to_dict()}

    def recall_memories(query: str, limit: int = 6) -> dict[str, Any]:
        q_emb = embed_fn(query) if embed_fn else None
        items = memory.recall_memories(query=query, limit=max(1, min(20, limit)), query_embedding=q_emb)
        return {"ok": True, "count": len(items), "memories": [m.to_dict() for m in items]}

    def forget_memory(memory_id: int) -> dict[str, Any]:
        deleted = memory.delete_memory(int(memory_id))
        return {"ok": deleted, "memory_id": memory_id}

    def manage_tasks(
        action: str,
        title: str = "",
        notes: str = "",
        due_at: str = "",
        priority: str = "",
        status: str = "",
        task_id: int | None = None,
    ) -> dict[str, Any]:
        act = action.strip().lower()
        if act == "add":
            task = memory.add_task(
                title=title,
                notes=notes,
                due_at=due_at,
                priority=priority or "normal",
            )
            return {"ok": True, "task": task.to_dict()}
        if act == "list":
            tasks = memory.list_tasks(status=status or None)
            return {"ok": True, "tasks": [t.to_dict() for t in tasks]}
        if act == "update":
            if task_id is None:
                return {"ok": False, "error": "task_id is required for update."}
            updated = memory.update_task(
                task_id=int(task_id),
                status=status or None,
                title=title or None,
                notes=notes if notes != "" else None,
                due_at=due_at if due_at != "" else None,
                priority=priority or None,
            )
            if updated is None:
                return {"ok": False, "error": f"Task {task_id} not found."}
            return {"ok": True, "task": updated.to_dict()}
        if act == "delete":
            if task_id is None:
                return {"ok": False, "error": "task_id is required for delete."}
            return {"ok": memory.delete_task(int(task_id)), "task_id": task_id}
        return {"ok": False, "error": f"Unsupported action '{action}'. Use add, list, update, or delete."}

    registry.register(
        ToolSpec(
            name="remember_fact",
            description="Store an important long-term fact, user preference, project detail, or person note in persistent memory.",
            category="memory",
            risk_level="safe",
            parameters={
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "Concise statement of the fact or preference to remember."},
                    "category": {
                        "type": "string",
                        "enum": ["preference", "fact", "project", "person", "routine", "note"],
                        "description": "Memory category.",
                    },
                    "importance": {
                        "type": "integer",
                        "description": "Importance from 1 (low) to 5 (critical).",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional short keyword tags.",
                    },
                },
                "required": ["content"],
            },
            handler=remember_fact,
        )
    )

    registry.register(
        ToolSpec(
            name="recall_memories",
            description="Search persistent long-term memory for facts, preferences, or past project context.",
            category="memory",
            risk_level="safe",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query or topic to recall."},
                    "limit": {"type": "integer", "description": "Maximum number of memories to return (default 6)."},
                },
                "required": ["query"],
            },
            handler=recall_memories,
        )
    )

    registry.register(
        ToolSpec(
            name="forget_memory",
            description="Delete an outdated or incorrect memory by its numeric ID.",
            category="memory",
            risk_level="mutating",
            parameters={
                "type": "object",
                "properties": {
                    "memory_id": {"type": "integer", "description": "ID of the memory to remove."},
                },
                "required": ["memory_id"],
            },
            handler=forget_memory,
        )
    )

    registry.register(
        ToolSpec(
            name="manage_tasks",
            description="Create, list, update, or delete the user's tasks and reminders.",
            category="memory",
            risk_level="safe",
            risk_level_fn=lambda args: (
                "mutating" if str(args.get("action", "")).strip().lower() == "delete" else "safe"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "list", "update", "delete"],
                        "description": "Task operation to perform.",
                    },
                    "title": {"type": "string", "description": "Task title (for add or update)."},
                    "notes": {"type": "string", "description": "Optional extra details."},
                    "due_at": {"type": "string", "description": "Optional due date/time string."},
                    "priority": {"type": "string", "enum": ["low", "normal", "high"]},
                    "status": {"type": "string", "enum": ["pending", "in_progress", "done", "cancelled"]},
                    "task_id": {"type": "integer", "description": "Task ID (required for update or delete)."},
                },
                "required": ["action"],
            },
            handler=manage_tasks,
        )
    )

"""Tests for persistent SQLite memory, tasks, and conversation store."""

from __future__ import annotations

from pathlib import Path

from jarvis.memory import MemoryStore


def test_memory_add_dedup_recall_and_delete(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "jarvis.db")
    try:
        m1 = store.add_memory(
            "User prefers concise bullet points and Python 3.12.",
            category="preference",
            importance=4,
            tags=["style", "python"],
            embedding=[1.0, 0.0, 0.0],
        )
        assert m1.id > 0
        assert m1.category == "preference"

        # Upsert same content merges tags and bumps importance
        m1_dup = store.add_memory(
            "User prefers concise bullet points and Python 3.12.",
            category="preference",
            importance=5,
            tags=["coding"],
        )
        assert m1_dup.id == m1.id
        assert m1_dup.importance == 5
        assert set(m1_dup.tags) == {"coding", "python", "style"}

        store.add_memory(
            "User's dog is named Nova.",
            category="fact",
            importance=2,
            tags=["pet"],
            embedding=[0.0, 1.0, 0.0],
        )

        recalled = store.recall_memories("python style", limit=5, query_embedding=[0.98, 0.02, 0.0])
        assert len(recalled) >= 1
        assert recalled[0].id == m1.id
        assert recalled[0].access_count >= 1

        assert store.delete_memory(m1.id) is True
        assert store.delete_memory(m1.id) is False
    finally:
        store.close()


def test_tasks_crud(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "jarvis.db")
    try:
        task = store.add_task("Prepare morning briefing", notes="Include weather and calendar", priority="high")
        assert task.status == "pending"
        assert task.priority == "high"

        pending = store.list_tasks(status="pending")
        assert len(pending) == 1

        updated = store.update_task(task.id, status="done")
        assert updated is not None
        assert updated.status == "done"

        assert store.delete_task(task.id) is True
        assert store.list_tasks() == []
    finally:
        store.close()


def test_conversation_history(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "jarvis.db")
    try:
        store.append_message("user", "Hello Jarvis", session_id="s1")
        store.append_message("assistant", "Good afternoon, sir.", session_id="s1", metadata={"tools": []})
        store.append_message("user", "Other session", session_id="s2")

        msgs = store.get_recent_messages("s1")
        assert [m.role for m in msgs] == ["user", "assistant"]
        assert msgs[1].content == "Good afternoon, sir."

        cleared = store.clear_messages("s1")
        assert cleared == 2
        assert store.get_recent_messages("s1") == []
        assert len(store.get_recent_messages("s2")) == 1
    finally:
        store.close()

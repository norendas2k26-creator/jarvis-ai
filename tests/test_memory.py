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


def test_fts5_bm25_ranking_prefers_stronger_match(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "jarvis.db")
    try:
        weak = store.add_memory("Weekly planning notes for Friday.", importance=3)
        strong = store.add_memory(
            "Solar telemetry solar panels solar inverter calibration notes.",
            importance=3,
        )
        mid = store.add_memory("Notes about solar roof inspection.", importance=3)
        recalled = store.recall_memories("solar telemetry", limit=5)
        assert len(recalled) >= 2
        assert recalled[0].id == strong.id
        assert recalled[1].id == mid.id
        assert recalled[0].score > recalled[1].score
        assert all(m.id != weak.id for m in recalled)
    finally:
        store.close()


def test_binary_and_legacy_json_embeddings_and_passive_recall(tmp_path: Path) -> None:
    import json

    store = MemoryStore(tmp_path / "jarvis.db")
    try:
        m_bin = store.add_memory("Uses compact binary vectors.", embedding=[1.0, 0.0, 0.0])
        raw_row = store._conn.execute("SELECT embedding FROM memories WHERE id = ?", (m_bin.id,)).fetchone()
        assert isinstance(raw_row["embedding"], (bytes, bytearray))
        assert len(raw_row["embedding"]) == 12  # 3 float32 values

        # Legacy JSON embedding row should still decode and rank properly
        store._conn.execute(
            """
            INSERT INTO memories
                (category, content, importance, tags, embedding, created_at, updated_at, last_accessed_at, access_count)
            VALUES ('fact', 'Legacy JSON vector item.', 3, '[]', ?, '2026-01-01', '2026-01-01', '2026-01-01', 0)
            """,
            (json.dumps([0.0, 1.0, 0.0]),),
        )
        store._conn.commit()
        store._embedding_cache = None

        recalled_passive = store.recall_memories("unrelated", query_embedding=[0.0, 1.0, 0.0], update_access=False)
        assert recalled_passive[0].content == "Legacy JSON vector item."
        assert recalled_passive[0].access_count == 0

        # Confirm access_count in DB was not incremented
        check = store._conn.execute(
            "SELECT access_count FROM memories WHERE content = 'Legacy JSON vector item.'"
        ).fetchone()
        assert check["access_count"] == 0

        # Deleting invalidates cache cleanly
        assert store.delete_memory(m_bin.id) is True
        assert store._embedding_cache is None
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

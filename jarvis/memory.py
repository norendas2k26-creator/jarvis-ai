"""Persistent SQLite memory, task, and conversation store for JARVIS."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from array import array
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _encode_embedding(embedding: list[float] | None) -> bytes | None:
    if not embedding:
        return None
    buf = array("f", (float(v) for v in embedding))
    return buf.tobytes()


def _decode_embedding(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray, memoryview)):
        data = bytes(raw)
        if not data or len(data) % 4 != 0:
            return None
        buf = array("f")
        buf.frombytes(data)
        return list(buf)
    if isinstance(raw, str):
        try:
            vec = json.loads(raw)
            return [float(v) for v in vec] if isinstance(vec, list) else None
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
    return None


@dataclass(slots=True)
class MemoryItem:
    id: int
    category: str
    content: str
    importance: int
    tags: list[str]
    created_at: str
    updated_at: str
    last_accessed_at: str
    access_count: int
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _encode_embedding(embedding: list[float] | None) -> bytes | None:
    if not embedding:
        return None
    buf = array("f", (float(v) for v in embedding))
    return buf.tobytes()


def _decode_embedding(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray, memoryview)):
        data = bytes(raw)
        if not data or len(data) % 4 != 0:
            return None
        buf = array("f")
        buf.frombytes(data)
        return list(buf)
    if isinstance(raw, str):
        try:
            vec = json.loads(raw)
            return [float(v) for v in vec] if isinstance(vec, list) else None
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
    return None


@dataclass(slots=True)
class TaskItem:
    id: int
    title: str
    notes: str
    due_at: str
    priority: str
    status: str
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _encode_embedding(embedding: list[float] | None) -> bytes | None:
    if not embedding:
        return None
    buf = array("f", (float(v) for v in embedding))
    return buf.tobytes()


def _decode_embedding(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray, memoryview)):
        data = bytes(raw)
        if not data or len(data) % 4 != 0:
            return None
        buf = array("f")
        buf.frombytes(data)
        return list(buf)
    if isinstance(raw, str):
        try:
            vec = json.loads(raw)
            return [float(v) for v in vec] if isinstance(vec, list) else None
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
    return None


@dataclass(slots=True)
class MessageItem:
    id: int
    session_id: str
    role: str
    content: str
    metadata: dict[str, Any]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MemoryStore:
    """Thread-safe SQLite store for long-term memories, tasks, and chat history."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._fts_enabled = False
        self._embedding_cache: dict[int, list[float]] | None = None
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL DEFAULT 'fact',
                    content TEXT NOT NULL,
                    importance INTEGER NOT NULL DEFAULT 3,
                    tags TEXT NOT NULL DEFAULT '[]',
                    embedding TEXT DEFAULT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_accessed_at TEXT NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    due_at TEXT NOT NULL DEFAULT '',
                    priority TEXT NOT NULL DEFAULT 'normal',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL DEFAULT 'default',
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session
                    ON messages(session_id, id);
                CREATE INDEX IF NOT EXISTS idx_tasks_status
                    ON tasks(status, id);
                """
            )
            try:
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                        content,
                        category,
                        tags,
                        content='memories',
                        content_rowid='id'
                    );
                    """
                )
                self._conn.executescript(
                    """
                    CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                        INSERT INTO memories_fts(rowid, content, category, tags)
                        VALUES (new.id, new.content, new.category, new.tags);
                    END;
                    CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                        INSERT INTO memories_fts(memories_fts, rowid, content, category, tags)
                        VALUES ('delete', old.id, old.content, old.category, old.tags);
                    END;
                    CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                        INSERT INTO memories_fts(memories_fts, rowid, content, category, tags)
                        VALUES ('delete', old.id, old.content, old.category, old.tags);
                        INSERT INTO memories_fts(rowid, content, category, tags)
                        VALUES (new.id, new.content, new.category, new.tags);
                    END;
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
            self._conn.commit()

    def _row_to_memory(self, row: sqlite3.Row, score: float = 0.0) -> MemoryItem:
        try:
            tags = json.loads(row["tags"]) if row["tags"] else []
        except json.JSONDecodeError:
            tags = []
        return MemoryItem(
            id=int(row["id"]),
            category=str(row["category"]),
            content=str(row["content"]),
            importance=int(row["importance"]),
            tags=[str(t) for t in tags],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            last_accessed_at=str(row["last_accessed_at"]),
            access_count=int(row["access_count"]),
            score=score,
        )

    def _row_to_task(self, row: sqlite3.Row) -> TaskItem:
        return TaskItem(
            id=int(row["id"]),
            title=str(row["title"]),
            notes=str(row["notes"]),
            due_at=str(row["due_at"]),
            priority=str(row["priority"]),
            status=str(row["status"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def _get_embedding_cache(self) -> dict[int, list[float]]:
        if self._embedding_cache is None:
            cache: dict[int, list[float]] = {}
            rows = self._conn.execute(
                "SELECT id, embedding FROM memories WHERE embedding IS NOT NULL"
            ).fetchall()
            for r in rows:
                vec = _decode_embedding(r["embedding"])
                if vec:
                    cache[int(r["id"])] = vec
            self._embedding_cache = cache
        return self._embedding_cache

    def add_memory(
        self,
        content: str,
        category: str = "fact",
        importance: int = 3,
        tags: list[str] | None = None,
        embedding: list[float] | None = None,
    ) -> MemoryItem:
        """Save or update a long-term memory."""
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Memory content cannot be empty.")
        importance = max(1, min(5, int(importance)))
        clean_tags = sorted({t.strip().lower() for t in (tags or []) if t.strip()})
        now = _utc_now()
        emb_blob = _encode_embedding(embedding)
        tags_json = json.dumps(clean_tags)

        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM memories WHERE lower(trim(content)) = lower(?)",
                (cleaned,),
            ).fetchone()
            if existing is not None:
                merged_tags = sorted(set(json.loads(existing["tags"] or "[]")) | set(clean_tags))
                new_importance = max(int(existing["importance"]), importance)
                self._conn.execute(
                    """
                    UPDATE memories
                    SET category = ?, importance = ?, tags = ?,
                        embedding = COALESCE(?, embedding),
                        updated_at = ?, last_accessed_at = ?
                    WHERE id = ?
                    """,
                    (
                        category,
                        new_importance,
                        json.dumps(merged_tags),
                        emb_blob,
                        now,
                        now,
                        existing["id"],
                    ),
                )
                self._conn.commit()
                self._embedding_cache = None
                row = self._conn.execute(
                    "SELECT * FROM memories WHERE id = ?",
                    (existing["id"],),
                ).fetchone()
                return self._row_to_memory(row, score=1.0)

            cur = self._conn.execute(
                """
                INSERT INTO memories
                    (category, content, importance, tags, embedding, created_at, updated_at, last_accessed_at, access_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (category, cleaned, importance, tags_json, emb_blob, now, now, now),
            )
            self._conn.commit()
            self._embedding_cache = None
            row = self._conn.execute(
                "SELECT * FROM memories WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return self._row_to_memory(row, score=1.0)

    def list_memories(self, category: str | None = None, limit: int = 50) -> list[MemoryItem]:
        with self._lock:
            if category:
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE category = ? ORDER BY importance DESC, updated_at DESC LIMIT ?",
                    (category, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM memories ORDER BY importance DESC, updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._row_to_memory(r) for r in rows]

    def recall_memories(
        self,
        query: str,
        limit: int = 6,
        query_embedding: list[float] | None = None,
        update_access: bool = True,
    ) -> list[MemoryItem]:
        """Search memories using hybrid semantic similarity + lexical matching."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return self.list_memories(limit=limit)

        tokens = [t for t in re.findall(r"[a-zA-Z0-9_]+", cleaned_query.lower()) if len(t) > 1]
        scored: dict[int, tuple[sqlite3.Row, float]] = {}

        with self._lock:
            # 1. FTS5 lexical match when available
            if self._fts_enabled and tokens:
                fts_expr = " OR ".join(f'"{t}"*' for t in tokens[:8])
                try:
                    fts_rows = self._conn.execute(
                        """
                        SELECT m.*, bm25(memories_fts) AS rank
                        FROM memories_fts f
                        JOIN memories m ON m.id = f.rowid
                        WHERE memories_fts MATCH ?
                        ORDER BY rank ASC
                        LIMIT ?
                        """,
                        (fts_expr, limit * 3),
                    ).fetchall()
                    # bm25 in SQLite FTS5 is negative for better matches (more negative = more relevant)
                    strengths = [max(0.0, -float(r["rank"] or 0.0)) for r in fts_rows]
                    max_strength = max(strengths, default=0.0)
                    if max_strength > 0.0:
                        for r, strength in zip(fts_rows, strengths):
                            lexical = 0.2 + 0.45 * (strength / max_strength)
                            scored[int(r["id"])] = (r, lexical)
                except sqlite3.OperationalError:
                    pass

            # 2. Scan rows for fallback substring match + cached vector similarity + importance
            emb_cache = self._get_embedding_cache() if query_embedding else {}
            all_rows = self._conn.execute("SELECT * FROM memories").fetchall()
            for r in all_rows:
                mid = int(r["id"])
                base_score = scored[mid][1] if mid in scored else 0.0

                if mid not in scored and tokens:
                    haystack = f"{r['content']} {r['category']} {r['tags']}".lower()
                    hits = sum(1 for t in tokens if t in haystack)
                    token_ratio = hits / len(tokens)
                    base_score = token_ratio * 0.6

                if query_embedding and mid in emb_cache:
                    sim = max(0.0, _cosine_similarity(query_embedding, emb_cache[mid]))
                    base_score += sim * 0.85

                if base_score > 0.05:
                    importance_boost = (int(r["importance"]) / 5.0) * 0.15
                    scored[mid] = (r, base_score + importance_boost)

            ranked = sorted(scored.values(), key=lambda item: item[1], reverse=True)[:limit]
            if ranked:
                items: list[MemoryItem] = []
                if update_access:
                    now = _utc_now()
                    ids = [int(r["id"]) for r, _ in ranked]
                    placeholders = ",".join("?" for _ in ids)
                    self._conn.execute(
                        f"""
                        UPDATE memories
                        SET access_count = access_count + 1,
                            last_accessed_at = ?
                        WHERE id IN ({placeholders})
                        """,
                        [now, *ids],
                    )
                    self._conn.commit()
                    for r, s in ranked:
                        item = self._row_to_memory(r, score=round(s, 4))
                        item.access_count += 1
                        item.last_accessed_at = now
                        items.append(item)
                else:
                    for r, s in ranked:
                        items.append(self._row_to_memory(r, score=round(s, 4)))
                return items
            return []

    def has_memories(self) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM memories LIMIT 1").fetchone()
            return row is not None

    def has_embedded_memories(self) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM memories WHERE embedding IS NOT NULL LIMIT 1"
            ).fetchone()
            return row is not None

    def delete_memory(self, memory_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self._conn.commit()
            if cur.rowcount > 0:
                self._embedding_cache = None
                return True
            return False

    # --- Tasks / Reminders ---

    def add_task(
        self,
        title: str,
        notes: str = "",
        due_at: str = "",
        priority: str = "normal",
    ) -> TaskItem:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Task title cannot be empty.")
        if priority not in {"low", "normal", "high"}:
            priority = "normal"
        now = _utc_now()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO tasks (title, notes, due_at, priority, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'pending', ?, ?)
                """,
                (clean_title, notes.strip(), due_at.strip(), priority, now, now),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_task(row)

    def list_tasks(self, status: str | None = None, limit: int = 50) -> list[TaskItem]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM tasks ORDER BY CASE status WHEN 'in_progress' THEN 0 WHEN 'pending' THEN 1 ELSE 2 END, id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._row_to_task(r) for r in rows]

    def update_task(
        self,
        task_id: int,
        status: str | None = None,
        title: str | None = None,
        notes: str | None = None,
        due_at: str | None = None,
        priority: str | None = None,
    ) -> TaskItem | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                return None
            new_status = status if status in {"pending", "in_progress", "done", "cancelled"} else row["status"]
            new_title = title.strip() if title and title.strip() else row["title"]
            new_notes = notes.strip() if notes is not None else row["notes"]
            new_due = due_at.strip() if due_at is not None else row["due_at"]
            new_priority = priority if priority in {"low", "normal", "high"} else row["priority"]
            now = _utc_now()
            self._conn.execute(
                """
                UPDATE tasks
                SET status = ?, title = ?, notes = ?, due_at = ?, priority = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_status, new_title, new_notes, new_due, new_priority, now, task_id),
            )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(updated)

    def delete_task(self, task_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # --- Conversation History ---

    def append_message(
        self,
        role: str,
        content: str,
        session_id: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> MessageItem:
        now = _utc_now()
        meta_json = json.dumps(metadata or {})
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO messages (session_id, role, content, metadata, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, meta_json, now),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)).fetchone()
            return MessageItem(
                id=int(row["id"]),
                session_id=str(row["session_id"]),
                role=str(row["role"]),
                content=str(row["content"]),
                metadata=json.loads(row["metadata"] or "{}"),
                created_at=str(row["created_at"]),
            )

    def get_recent_messages(self, session_id: str = "default", limit: int = 24) -> list[MessageItem]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?
                ) sub ORDER BY id ASC
                """,
                (session_id, limit),
            ).fetchall()
            return [
                MessageItem(
                    id=int(r["id"]),
                    session_id=str(r["session_id"]),
                    role=str(r["role"]),
                    content=str(r["content"]),
                    metadata=json.loads(r["metadata"] or "{}"),
                    created_at=str(r["created_at"]),
                )
                for r in rows
            ]

    def clear_messages(self, session_id: str = "default") -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._conn.commit()
            return cur.rowcount

"""SQLite persistence layer for documents, chunks, tasks, steps, and run events."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable

from local_study_agent.schemas import Chunk, Document, RunEvent, Step, Task


class SQLiteStore:
    """Thread-safe lightweight SQLite store for metadata and audit logs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    file_hash TEXT NOT NULL UNIQUE,
                    source TEXT NOT NULL,
                    license TEXT NOT NULL,
                    file_format TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    imported_at TEXT NOT NULL,
                    page_count INTEGER,
                    char_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    doc_title TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    location TEXT NOT NULL,
                    page_number INTEGER,
                    section TEXT NOT NULL,
                    paragraph_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    token_count INTEGER,
                    text_hash TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    doc_ids_json TEXT NOT NULL,
                    output_requirements_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    budget_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS steps (
                    step_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
                    step_index INTEGER NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    depends_on_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_summary TEXT NOT NULL,
                    error TEXT
                );

                CREATE TABLE IF NOT EXISTS run_events (
                    event_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    cost_cny REAL NOT NULL,
                    done_reason TEXT,
                    error TEXT,
                    escalation_reason TEXT,
                    metadata_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_run_events_task_id ON run_events(task_id);
                """
            )

    # --- Documents ---
    def get_document_by_hash(self, file_hash: str) -> Document | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
            ).fetchone()
        return self._row_to_document(row) if row else None

    def get_document(self, doc_id: str) -> Document | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(self) -> list[Document]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY imported_at ASC, doc_id ASC"
            ).fetchall()
        return [self._row_to_document(r) for r in rows]

    def save_document_and_chunks(self, doc: Document, chunks: list[Chunk]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, title, file_hash, source, license, file_format,
                    source_path, imported_at, page_count, char_count, chunk_count, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.doc_id,
                    doc.title,
                    doc.file_hash,
                    doc.source,
                    doc.license,
                    doc.file_format,
                    doc.source_path,
                    doc.imported_at,
                    doc.page_count,
                    doc.char_count,
                    len(chunks),
                    json.dumps(doc.metadata, ensure_ascii=False),
                ),
            )
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, doc_title, chunk_index, location,
                    page_number, section, paragraph_index, text, char_count,
                    token_count, text_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.doc_title,
                        c.chunk_index,
                        c.location,
                        c.page_number,
                        c.section,
                        c.paragraph_index,
                        c.text,
                        c.char_count,
                        c.token_count,
                        c.text_hash,
                    )
                    for c in chunks
                ],
            )

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        return cur.rowcount > 0

    # --- Chunks ---
    def list_chunks(self, doc_ids: Iterable[str] | None = None) -> list[Chunk]:
        with self._connect() as conn:
            if doc_ids is not None:
                id_list = list(doc_ids)
                if not id_list:
                    return []
                placeholders = ",".join("?" for _ in id_list)
                rows = conn.execute(
                    f"SELECT * FROM chunks WHERE doc_id IN ({placeholders}) ORDER BY doc_id ASC, chunk_index ASC",
                    id_list,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chunks ORDER BY doc_id ASC, chunk_index ASC"
                ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[Chunk]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", chunk_ids
            ).fetchall()
        by_id = {r["chunk_id"]: self._row_to_chunk(r) for r in rows}
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    def count_chunks(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
        return int(row["cnt"]) if row else 0

    # --- Tasks, Steps, Events ---
    def save_task(self, task: Task) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, goal, doc_ids_json, output_requirements_json,
                    status, budget_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    goal = excluded.goal,
                    doc_ids_json = excluded.doc_ids_json,
                    output_requirements_json = excluded.output_requirements_json,
                    status = excluded.status,
                    budget_json = excluded.budget_json
                """,
                (
                    task.task_id,
                    task.goal,
                    json.dumps(task.doc_ids, ensure_ascii=False),
                    json.dumps(task.output_requirements, ensure_ascii=False),
                    task.status,
                    task.budget.model_dump_json(),
                    task.created_at,
                ),
            )

    def list_tasks(self, limit: int = 50) -> list[Task]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            Task(
                task_id=r["task_id"],
                goal=r["goal"],
                doc_ids=json.loads(r["doc_ids_json"]),
                output_requirements=json.loads(r["output_requirements_json"]),
                status=r["status"],
                budget=json.loads(r["budget_json"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def get_task(self, task_id: str) -> Task | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        if not row:
            return None
        return Task(
            task_id=row["task_id"],
            goal=row["goal"],
            doc_ids=json.loads(row["doc_ids_json"]),
            output_requirements=json.loads(row["output_requirements_json"]),
            status=row["status"],
            budget=json.loads(row["budget_json"]),
            created_at=row["created_at"],
        )

    def save_step(self, step: Step) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO steps (
                    step_id, task_id, step_index, tool_name, arguments_json,
                    depends_on_json, status, result_summary, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    step.step_id,
                    step.task_id,
                    step.step_index,
                    step.tool_name,
                    json.dumps(step.arguments, ensure_ascii=False),
                    json.dumps(step.depends_on, ensure_ascii=False),
                    step.status,
                    step.result_summary,
                    step.error,
                ),
            )

    def list_steps(self, task_id: str) -> list[Step]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM steps WHERE task_id = ? ORDER BY step_index ASC, step_id ASC",
                (task_id,),
            ).fetchall()
        return [
            Step(
                step_id=r["step_id"],
                task_id=r["task_id"],
                step_index=int(r["step_index"]),
                tool_name=r["tool_name"],
                arguments=json.loads(r["arguments_json"]),
                depends_on=json.loads(r["depends_on_json"]),
                status=r["status"],
                result_summary=r["result_summary"],
                error=r["error"],
            )
            for r in rows
        ]

    def log_event(self, event: RunEvent) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO run_events (
                    event_id, timestamp, task_id, stage, model_id, tool_name,
                    latency_ms, prompt_tokens, completion_tokens, cost_cny,
                    done_reason, error, escalation_reason, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.timestamp,
                    event.task_id,
                    event.stage,
                    event.model_id,
                    event.tool_name,
                    event.latency_ms,
                    event.prompt_tokens,
                    event.completion_tokens,
                    event.cost_cny,
                    event.done_reason,
                    event.error,
                    event.escalation_reason,
                    json.dumps(event.metadata, ensure_ascii=False),
                ),
            )

    def list_events(self, limit: int = 200, task_id: str | None = None) -> list[RunEvent]:
        with self._connect() as conn:
            if task_id:
                rows = conn.execute(
                    "SELECT * FROM run_events WHERE task_id = ? ORDER BY timestamp DESC LIMIT ?",
                    (task_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM run_events ORDER BY timestamp DESC LIMIT ?", (limit,)
                ).fetchall()
        return [
            RunEvent(
                event_id=r["event_id"],
                timestamp=r["timestamp"],
                task_id=r["task_id"],
                stage=r["stage"],
                model_id=r["model_id"],
                tool_name=r["tool_name"],
                latency_ms=float(r["latency_ms"]),
                prompt_tokens=r["prompt_tokens"],
                completion_tokens=r["completion_tokens"],
                cost_cny=float(r["cost_cny"]),
                done_reason=r["done_reason"],
                error=r["error"],
                escalation_reason=r["escalation_reason"],
                metadata=json.loads(r["metadata_json"]),
            )
            for r in rows
        ]

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> Document:
        return Document(
            doc_id=row["doc_id"],
            title=row["title"],
            file_hash=row["file_hash"],
            source=row["source"],
            license=row["license"],
            file_format=row["file_format"],
            source_path=row["source_path"],
            imported_at=row["imported_at"],
            page_count=row["page_count"],
            char_count=row["char_count"],
            chunk_count=row["chunk_count"],
            metadata=json.loads(row["metadata_json"]),
        )

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            doc_title=row["doc_title"],
            chunk_index=row["chunk_index"],
            location=row["location"],
            page_number=row["page_number"],
            section=row["section"],
            paragraph_index=row["paragraph_index"],
            text=row["text"],
            char_count=row["char_count"],
            token_count=row["token_count"],
            text_hash=row["text_hash"],
        )

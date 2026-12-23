"""HITL-governed Verified Q&A Memory with SHA-256 IDs, content-hash invalidation, and Jalali expiry eviction."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from bimeh_ai.config import settings
from bimeh_ai.core.jalali import is_jalali_expired
from bimeh_ai.core.persian import normalize_persian, tokenize_persian

MemoryStatus = Literal["pending_review", "verified", "expired", "invalidated", "rejected"]


class MemoryEntry(BaseModel):
    memory_id: str
    question_fa: str
    answer_fa: str
    domain_scope: str
    intent: str
    source_post_ids: list[int] = Field(default_factory=list)
    source_content_hashes: dict[str, str] = Field(default_factory=dict)
    source_max_modified_jalali: str = ""
    expires_jalali: str | None = None
    status: MemoryStatus = "pending_review"
    reviewer_note: str = ""
    created_jalali: str = ""
    updated_jalali: str = ""


def deterministic_memory_id(domain_scope: str, intent: str, question_fa: str) -> str:
    canonical = f"{domain_scope}|{intent}|{normalize_persian(question_fa)}"
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"mem_{domain_scope}_{digest}"


class QAMemoryStore:
    """SQLite-backed HITL memory store (also safe offline/CI without Qdrant server running)."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.memory_sqlite_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS qa_memory (
                    memory_id TEXT PRIMARY KEY,
                    question_fa TEXT NOT NULL,
                    answer_fa TEXT NOT NULL,
                    domain_scope TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    source_post_ids_json TEXT NOT NULL,
                    source_content_hashes_json TEXT NOT NULL,
                    source_max_modified_jalali TEXT NOT NULL,
                    expires_jalali TEXT,
                    status TEXT NOT NULL,
                    reviewer_note TEXT NOT NULL DEFAULT '',
                    created_jalali TEXT NOT NULL,
                    updated_jalali TEXT NOT NULL
                )
                """
            )

    def _row_to_entry(self, row: sqlite3.Row) -> MemoryEntry:
        return MemoryEntry(
            memory_id=row["memory_id"],
            question_fa=row["question_fa"],
            answer_fa=row["answer_fa"],
            domain_scope=row["domain_scope"],
            intent=row["intent"],
            source_post_ids=json.loads(row["source_post_ids_json"]),
            source_content_hashes=json.loads(row["source_content_hashes_json"]),
            source_max_modified_jalali=row["source_max_modified_jalali"],
            expires_jalali=row["expires_jalali"],
            status=row["status"],
            reviewer_note=row["reviewer_note"],
            created_jalali=row["created_jalali"],
            updated_jalali=row["updated_jalali"],
        )

    def propose(self, entry: MemoryEntry) -> MemoryEntry:
        """Strictly inserts/updates new AI drafts as 'pending_review' — never auto-verified!"""
        safe = entry.model_copy(update={"status": "pending_review"})
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT status FROM qa_memory WHERE memory_id = ?", (safe.memory_id,)
            ).fetchone()
            if existing and existing["status"] in ("verified", "rejected", "invalidated"):
                return self.get(safe.memory_id) or safe
            conn.execute(
                """
                INSERT INTO qa_memory (
                    memory_id, question_fa, answer_fa, domain_scope, intent,
                    source_post_ids_json, source_content_hashes_json,
                    source_max_modified_jalali, expires_jalali, status,
                    reviewer_note, created_jalali, updated_jalali
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    answer_fa=excluded.answer_fa,
                    source_post_ids_json=excluded.source_post_ids_json,
                    source_content_hashes_json=excluded.source_content_hashes_json,
                    source_max_modified_jalali=excluded.source_max_modified_jalali,
                    expires_jalali=excluded.expires_jalali,
                    updated_jalali=excluded.updated_jalali
                """,
                (
                    safe.memory_id,
                    safe.question_fa,
                    safe.answer_fa,
                    safe.domain_scope,
                    safe.intent,
                    json.dumps(safe.source_post_ids),
                    json.dumps(safe.source_content_hashes),
                    safe.source_max_modified_jalali,
                    safe.expires_jalali,
                    safe.status,
                    safe.reviewer_note,
                    safe.created_jalali,
                    safe.updated_jalali,
                ),
            )
        return safe

    def get(self, memory_id: str) -> MemoryEntry | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM qa_memory WHERE memory_id = ?", (memory_id,)).fetchone()
            return self._row_to_entry(row) if row else None

    def review(
        self,
        memory_id: str,
        *,
        action: Literal["approve", "reject"],
        edited_answer_fa: str | None = None,
        reviewer_note: str = "",
        updated_jalali: str = "",
    ) -> MemoryEntry | None:
        new_status: MemoryStatus = "verified" if action == "approve" else "rejected"
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM qa_memory WHERE memory_id = ?", (memory_id,)).fetchone()
            if not cur:
                return None
            ans = edited_answer_fa.strip() if edited_answer_fa else cur["answer_fa"]
            conn.execute(
                """
                UPDATE qa_memory
                SET status = ?, answer_fa = ?, reviewer_note = ?, updated_jalali = ?
                WHERE memory_id = ?
                """,
                (new_status, ans, reviewer_note, updated_jalali or cur["updated_jalali"], memory_id),
            )
        return self.get(memory_id)

    def invalidate_by_article_hashes(self, current_hashes: dict[int, str], updated_jalali: str = "") -> list[str]:
        """Auto-invalidates any memory entry whose underlying source article content hash has changed."""
        invalidated: list[str] = []
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM qa_memory WHERE status = 'verified'").fetchall()
            for r in rows:
                stored_hashes = json.loads(r["source_content_hashes_json"])
                for pid_str, old_hash in stored_hashes.items():
                    new_hash = current_hashes.get(int(pid_str))
                    if new_hash and new_hash != old_hash:
                        conn.execute(
                            """
                            UPDATE qa_memory
                            SET status = 'invalidated',
                                reviewer_note = ?,
                                updated_jalali = ?
                            WHERE memory_id = ?
                            """,
                            (
                                f"ابطال خودکار به‌دلیل تغییر محتوای مقاله {pid_str}",
                                updated_jalali or r["updated_jalali"],
                                r["memory_id"],
                            ),
                        )
                        invalidated.append(r["memory_id"])
                        break
        return invalidated

    def list_entries(self, *, status: str | None = None, reference_jalali: str | None = None) -> list[MemoryEntry]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM qa_memory WHERE status = ? ORDER BY updated_jalali DESC", (status,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM qa_memory ORDER BY updated_jalali DESC").fetchall()
        out = [self._row_to_entry(r) for r in rows]
        if reference_jalali:
            for e in out:
                if e.status == "verified" and is_jalali_expired(e.expires_jalali, reference_jalali):
                    e.status = "expired"
        return out

    def search_verified(
        self,
        query: str,
        *,
        domain_scope: str,
        reference_jalali: str,
        min_jaccard: float = 0.38,
        limit: int = 2,
    ) -> list[tuple[MemoryEntry, float]]:
        """Returns ONLY human-verified, non-expired, domain-matching memory items (no self-poisoning)."""
        q_tokens = set(tokenize_persian(query))
        if not q_tokens:
            return []
        candidates = self.list_entries(status="verified", reference_jalali=reference_jalali)
        scored: list[tuple[MemoryEntry, float]] = []
        for entry in candidates:
            if entry.status != "verified" or entry.domain_scope != domain_scope:
                continue
            m_tokens = set(tokenize_persian(entry.question_fa))
            if not m_tokens:
                continue
            overlap = len(q_tokens & m_tokens)
            union = len(q_tokens | m_tokens)
            jaccard = overlap / max(union, 1)
            if jaccard >= min_jaccard:
                scored.append((entry, round(jaccard, 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

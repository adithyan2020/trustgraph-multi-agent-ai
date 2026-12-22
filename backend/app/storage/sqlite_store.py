from __future__ import annotations

import json
import sqlite3
import threading
from typing import Dict, List, Optional

from app.models.schemas import VerificationResponse


class VerificationAuditStore:
    """
    Thread-safe SQLite audit store persisting verification runs, Responsible AI judge
    scorecards, and full TrustGraph payloads for replay and compliance inspection.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS verification_runs (
                    request_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    experiment_variant TEXT NOT NULL,
                    overall_verdict TEXT NOT NULL,
                    overall_confidence REAL NOT NULL,
                    judge_score REAL NOT NULL,
                    passed_policy_gate INTEGER NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    input_preview TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_runs_created_at
                    ON verification_runs (created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_runs_session
                    ON verification_runs (session_id);
                """
            )
            self._conn.commit()

    def save_run(self, raw_text: str, resp: VerificationResponse) -> None:
        preview = " ".join(raw_text.strip().split())[:180]
        payload = resp.model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO verification_runs (
                    request_id, trace_id, session_id, experiment_variant,
                    overall_verdict, overall_confidence, judge_score,
                    passed_policy_gate, total_latency_ms, total_tokens,
                    estimated_cost_usd, cache_hit, input_preview, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resp.request_id,
                    resp.trace_id,
                    resp.session_id,
                    resp.experiment_variant,
                    resp.overall_verdict.value,
                    resp.overall_confidence,
                    resp.judge_scorecard.overall_score,
                    1 if resp.judge_scorecard.passed_policy_gate else 0,
                    resp.total_latency_ms,
                    resp.total_tokens,
                    resp.estimated_cost_usd,
                    1 if resp.cache_hit else 0,
                    preview,
                    payload,
                    resp.created_at,
                ),
            )
            self._conn.commit()

    def list_runs(self, limit: int = 25) -> List[Dict[str, object]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT request_id, trace_id, session_id, experiment_variant,
                       overall_verdict, overall_confidence, judge_score,
                       passed_policy_gate, total_latency_ms, total_tokens,
                       cache_hit, input_preview, created_at
                FROM verification_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "request_id": r["request_id"],
                "trace_id": r["trace_id"],
                "session_id": r["session_id"],
                "experiment_variant": r["experiment_variant"],
                "overall_verdict": r["overall_verdict"],
                "overall_confidence": r["overall_confidence"],
                "judge_score": r["judge_score"],
                "passed_policy_gate": bool(r["passed_policy_gate"]),
                "total_latency_ms": r["total_latency_ms"],
                "total_tokens": r["total_tokens"],
                "cache_hit": bool(r["cache_hit"]),
                "input_preview": r["input_preview"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_run(self, request_id: str) -> Optional[VerificationResponse]:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM verification_runs WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        if row is None:
            return None
        return VerificationResponse.model_validate(json.loads(row["payload_json"]))

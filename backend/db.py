import sqlite3
import json
from datetime import datetime, timezone


class Database:
    def __init__(self, path: str):
        self.path = path

    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self):
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    word_count INTEGER NOT NULL,
                    aggressiveness INTEGER NOT NULL,
                    essay TEXT NOT NULL,
                    paragraphs_json TEXT NOT NULL
                )
            """)

    def save_run(self, prompt, word_count, aggressiveness, essay, paragraph_scores) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO runs (created_at, prompt, word_count, aggressiveness, essay, paragraphs_json)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    datetime.now(timezone.utc).isoformat(),
                    prompt,
                    word_count,
                    aggressiveness,
                    essay,
                    json.dumps(paragraph_scores),
                ),
            )
            return cur.lastrowid

    def get_run(self, run_id: int) -> dict | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["paragraphs"] = json.loads(d.pop("paragraphs_json"))
            return d

    def list_runs(self, limit: int = 50) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT run_id, created_at, prompt, word_count, aggressiveness FROM runs ORDER BY run_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

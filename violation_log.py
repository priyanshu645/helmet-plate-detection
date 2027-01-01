"""Lightweight SQLite violation log for persisting Helmet & Triple-Riding records."""

from __future__ import annotations

import csv
import io
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "violations.db"


class ViolationLogDB:
    """Thread-safe lightweight SQLite store for traffic violation records."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    motorcycle_id INTEGER NOT NULL,
                    plate_number TEXT NOT NULL,
                    rider_count INTEGER NOT NULL,
                    helmet_count INTEGER NOT NULL DEFAULT 0,
                    no_helmet_count INTEGER NOT NULL DEFAULT 0,
                    violations TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    plate_confidence REAL NOT NULL DEFAULT 0.0
                )
                """
            )
            conn.commit()

    def log_entries(
        self,
        entries: Sequence[Dict[str, Any]],
        source_file: str,
        media_type: str = "image",
    ) -> int:
        """Persist violation records for motorcycles that have one or more violations."""
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        rows = []
        for entry in entries:
            viol_list = entry.get("violations") or []
            if not viol_list:
                continue
            rows.append((
                now_iso,
                source_file,
                media_type,
                int(entry.get("motorcycle_id", 1)),
                str(entry.get("plate_number") or "UNKNOWN"),
                int(entry.get("rider_count", 0)),
                int(entry.get("helmet_count", 0)),
                int(entry.get("no_helmet_count", 0)),
                ", ".join(str(v) for v in viol_list),
                float(entry.get("confidence", 0.0)),
                float(entry.get("plate_confidence", 0.0)),
            ))

        if not rows:
            return 0

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO violations (
                    timestamp, source_file, media_type, motorcycle_id,
                    plate_number, rider_count, helmet_count, no_helmet_count,
                    violations, confidence, plate_confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def get_recent(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM violations ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            )
            return [dict(row) for row in cur.fetchall()]

    def count(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("SELECT COUNT(*) FROM violations")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM violations")
            conn.commit()

    def export_csv(self) -> str:
        records = self.get_recent(limit=5000)
        buf = io.StringIO()
        fieldnames = [
            "id",
            "timestamp",
            "source_file",
            "media_type",
            "motorcycle_id",
            "plate_number",
            "rider_count",
            "helmet_count",
            "no_helmet_count",
            "violations",
            "confidence",
            "plate_confidence",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k, "") for k in fieldnames})
        return buf.getvalue()

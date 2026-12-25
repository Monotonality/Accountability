"""SQLite storage for tracked sessions and optional raw frame observations."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from types import TracebackType


DEFAULT_DB_PATH = Path("data/accountability.db")


def _to_iso(ts: datetime) -> str:
    if ts.tzinfo is None:
        return ts.astimezone().isoformat(timespec="seconds")
    return ts.isoformat(timespec="seconds")


def _parse_iso(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class AccountabilityDB:
    """Thin SQLite wrapper safe for concurrent dashboard reads (WAL mode)."""

    def __init__(self, path: Path = DEFAULT_DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                state TEXT NOT NULL,
                start_ts TEXT NOT NULL,
                end_ts TEXT,
                duration_s REAL,
                source TEXT NOT NULL DEFAULT 'auto'
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                raw_state TEXT NOT NULL,
                confirmed_state TEXT NOT NULL,
                confidence REAL,
                anchor_x REAL,
                anchor_y REAL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sessions_start_ts ON sessions(start_ts)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_observations_ts ON observations(ts)"
        )
        self._conn.commit()

    def close_open_sessions(self, end_ts: datetime) -> int:
        """Close any dangling sessions left open (e.g., after an abrupt exit)."""
        rows = self._conn.execute(
            "SELECT id, start_ts FROM sessions WHERE end_ts IS NULL"
        ).fetchall()
        end_iso = _to_iso(end_ts)
        end_cmp = _parse_iso(end_iso)
        for row in rows:
            start_dt = _parse_iso(row["start_ts"])
            duration = max(0.0, (end_cmp - start_dt).total_seconds())
            self._conn.execute(
                "UPDATE sessions SET end_ts = ?, duration_s = ? WHERE id = ?",
                (end_iso, duration, row["id"]),
            )
        if rows:
            self._conn.commit()
        return len(rows)

    def start_session(self, state: str, ts: datetime, source: str = "auto") -> int:
        """Close any currently open session and open a new one."""
        self.close_open_sessions(ts)
        cur = self._conn.execute(
            "INSERT INTO sessions (state, start_ts, source) VALUES (?, ?, ?)",
            (state, _to_iso(ts), source),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def log_observation(
        self,
        ts: datetime,
        raw_state: str,
        confirmed_state: str,
        confidence: float | None = None,
        anchor: tuple[float, float] | None = None,
    ) -> None:
        anchor_x, anchor_y = anchor if anchor is not None else (None, None)
        self._conn.execute(
            """
            INSERT INTO observations (ts, raw_state, confirmed_state, confidence, anchor_x, anchor_y)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (_to_iso(ts), raw_state, confirmed_state, confidence, anchor_x, anchor_y),
        )
        self._conn.commit()

    def get_daily_totals(self, day: date | None = None) -> dict[str, float]:
        """Return total seconds per state for the given local calendar date."""
        target = day or datetime.now().astimezone().date()
        prefix = target.isoformat()
        now = datetime.now().astimezone()
        rows = self._conn.execute(
            "SELECT state, start_ts, end_ts, duration_s FROM sessions WHERE start_ts LIKE ? ORDER BY start_ts",
            (f"{prefix}%",),
        ).fetchall()

        totals: dict[str, float] = {}
        for row in rows:
            if row["duration_s"] is not None:
                secs = float(row["duration_s"])
            elif row["end_ts"] is None:
                secs = max(0.0, (now - _parse_iso(row["start_ts"])).total_seconds())
            else:
                secs = max(
                    0.0,
                    (_parse_iso(row["end_ts"]) - _parse_iso(row["start_ts"])).total_seconds(),
                )
            totals[row["state"]] = totals.get(row["state"], 0.0) + secs
        return totals

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> AccountabilityDB:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

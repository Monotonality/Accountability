"""SQLite storage for tracked sessions and optional raw frame observations."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, time as dt_time, timedelta, timezone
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
        """Return total seconds per state for the given local calendar date (midnight-clipped)."""
        target = day or datetime.now().astimezone().date()
        totals: dict[str, float] = {}
        for session in self.get_sessions_for_day(target):
            state = str(session["state"])
            totals[state] = totals.get(state, 0.0) + float(session["duration_s"])
        return totals

    def get_sessions_for_day(self, day: date | None = None) -> list[dict]:
        """Return sessions overlapping the given local date, clipped to [00:00, 24:00)."""
        target = day or datetime.now().astimezone().date()
        now = datetime.now().astimezone()
        local_tz = now.tzinfo
        day_start = datetime.combine(target, dt_time.min, tzinfo=local_tz)
        day_end = day_start + timedelta(days=1)

        rows = self._conn.execute(
            "SELECT id, state, start_ts, end_ts, duration_s, source FROM sessions ORDER BY start_ts ASC"
        ).fetchall()

        sessions: list[dict] = []
        for row in rows:
            raw_start = _parse_iso(row["start_ts"]).astimezone(local_tz)
            is_open = row["end_ts"] is None
            raw_end = now if is_open else _parse_iso(row["end_ts"]).astimezone(local_tz)

            if raw_end <= day_start or raw_start >= day_end:
                continue

            clipped_start = max(raw_start, day_start)
            clipped_end = min(raw_end, day_end)
            duration_s = max(0.0, (clipped_end - clipped_start).total_seconds())
            start_min = (clipped_start - day_start).total_seconds() / 60.0
            end_min = (clipped_end - day_start).total_seconds() / 60.0

            sessions.append(
                {
                    "id": int(row["id"]),
                    "state": str(row["state"]),
                    "start_ts": raw_start.isoformat(timespec="seconds"),
                    "end_ts": None if is_open else raw_end.isoformat(timespec="seconds"),
                    "clipped_start_ts": clipped_start.isoformat(timespec="seconds"),
                    "clipped_end_ts": clipped_end.isoformat(timespec="seconds"),
                    "start_min": round(start_min, 3),
                    "end_min": round(end_min, 3),
                    "duration_s": round(duration_s, 1),
                    "is_open": is_open,
                    "source": str(row["source"]),
                }
            )
        return sessions

    def get_current_session(self) -> dict | None:
        """Return the currently open session, if any."""
        row = self._conn.execute(
            """
            SELECT id, state, start_ts, source
            FROM sessions
            WHERE end_ts IS NULL
            ORDER BY start_ts DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        now = datetime.now().astimezone()
        start_dt = _parse_iso(row["start_ts"]).astimezone(now.tzinfo)
        return {
            "id": int(row["id"]),
            "state": str(row["state"]),
            "start_ts": start_dt.isoformat(timespec="seconds"),
            "duration_s": round(max(0.0, (now - start_dt).total_seconds()), 1),
            "source": str(row["source"]),
        }

    def get_range_totals(self, days: int = 7, end_day: date | None = None) -> list[dict]:
        """Return per-day state totals for the `days` ending on `end_day` (inclusive)."""
        if days < 1:
            return []
        end = end_day or datetime.now().astimezone().date()
        results: list[dict] = []
        for offset in range(days - 1, -1, -1):
            d = end - timedelta(days=offset)
            totals = self.get_daily_totals(d)
            results.append(
                {
                    "date": d.isoformat(),
                    "totals": {k: round(v, 1) for k, v in totals.items()},
                    "total_s": round(sum(totals.values()), 1),
                }
            )
        return results

    def update_session_state(self, session_id: int, new_state: str) -> bool:
        """Relabel an existing session and mark its source as 'manual'."""
        cur = self._conn.execute(
            "UPDATE sessions SET state = ?, source = 'manual' WHERE id = ?",
            (new_state, session_id),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def delete_session(self, session_id: int) -> bool:
        """Delete a session row by ID."""
        cur = self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        self._conn.commit()
        return cur.rowcount > 0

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

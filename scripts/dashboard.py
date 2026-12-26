"""Local web dashboard server (serves built shadcn/React app + SQLite JSON API)."""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
import threading
import webbrowser
from datetime import date, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from accountability.db import DEFAULT_DB_PATH, AccountabilityDB
from accountability.preview import LivePreviewHub


REPO_ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = REPO_ROOT / "dashboard" / "dist"
LEGACY_INDEX = REPO_ROOT / "accountability" / "static" / "index.html"
ALLOWED_STATES = ("active", "idle", "away", "room_other")
_SESSION_PATH_RE = re.compile(r"^/api/sessions/(\d+)$")


def _parse_day(value: str | None) -> date:
    if not value:
        return datetime.now().astimezone().date()
    return date.fromisoformat(value)


def make_handler(
    db_path: Path,
    static_dir: Path = DIST_DIR,
    preview_hub: LivePreviewHub | None = None,
) -> type[BaseHTTPRequestHandler]:
    resolved_static = static_dir.resolve()

    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: object) -> None:
            return

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, cache_control: str = "no-store") -> None:
            if not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Asset not found."})
                return
            mime, _ = mimetypes.guess_type(str(path))
            content_type = mime or "application/octet-stream"
            if content_type.startswith(("text/", "application/javascript")):
                content_type = f"{content_type}; charset=utf-8"
            body = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path == "/api/day":
                date_val = qs.get("date", [None])[0]
                try:
                    target = _parse_day(date_val)
                except ValueError:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"detail": f"Invalid date '{date_val}'. Use YYYY-MM-DD."},
                    )
                    return

                now = datetime.now().astimezone()
                with AccountabilityDB(db_path) as db:
                    sessions = db.get_sessions_for_day(target)
                    totals: dict[str, float] = {}
                    for s in sessions:
                        totals[s["state"]] = totals.get(s["state"], 0.0) + float(s["duration_s"])
                    total_s = sum(totals.values())
                    percentages = {
                        k: round((v / total_s * 100.0), 1) if total_s > 0 else 0.0
                        for k, v in totals.items()
                    }
                    current = db.get_current_session()

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "date": target.isoformat(),
                        "is_today": target == now.date(),
                        "now_min": round(now.hour * 60 + now.minute + now.second / 60.0, 2),
                        "totals": {k: round(v, 1) for k, v in totals.items()},
                        "percentages": percentages,
                        "total_s": round(total_s, 1),
                        "sessions": sessions,
                        "current": current,
                        "allowed_states": list(ALLOWED_STATES),
                        "preview_available": preview_hub is not None,
                    },
                )
                return

            if parsed.path == "/api/preview/stream":
                if preview_hub is None:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"detail": "Live preview unavailable (tracker not attached)."},
                    )
                    return

                overlay_param = qs.get("overlay", ["0"])[0].lower()
                show_overlay = overlay_param in ("1", "true", "yes")

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                last_seq = 0
                with preview_hub.subscribe(overlay=show_overlay):
                    while not preview_hub.is_closed:
                        seq, jpeg = preview_hub.wait_for_frame(
                            last_seq, overlay=show_overlay, timeout=1.0
                        )
                        if jpeg is None:
                            continue
                        last_seq = seq
                        header = (
                            f"--frame\r\n"
                            f"Content-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpeg)}\r\n"
                            f"\r\n"
                        ).encode("ascii")
                        try:
                            self.wfile.write(header)
                            self.wfile.write(jpeg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                            break
                return

            if parsed.path == "/api/trends":
                days_raw = qs.get("days", ["7"])[0]
                end_raw = qs.get("end", [None])[0]
                try:
                    days = int(days_raw)
                    if not (1 <= days <= 60):
                        raise ValueError("days out of range")
                    end_day = _parse_day(end_raw)
                except ValueError:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"detail": "Invalid query parameters. Use days=1..60 and end=YYYY-MM-DD."},
                    )
                    return

                with AccountabilityDB(db_path) as db:
                    series = db.get_range_totals(days=days, end_day=end_day)
                self._send_json(
                    HTTPStatus.OK,
                    {"days": days, "end": end_day.isoformat(), "series": series},
                )
                return

            # Serve built shadcn/React bundle from dashboard/dist (fallback to legacy index.html).
            if resolved_static.is_dir() and (resolved_static / "index.html").is_file():
                rel = parsed.path.lstrip("/")
                if rel:
                    candidate = (resolved_static / rel).resolve()
                    if candidate.is_relative_to(resolved_static) and candidate.is_file():
                        cache = "public, max-age=31536000, immutable" if rel.startswith("assets/") else "no-store"
                        self._send_file(candidate, cache_control=cache)
                        return
                self._send_file(resolved_static / "index.html", cache_control="no-store")
                return

            if parsed.path in ("/", "/index.html"):
                self._send_file(LEGACY_INDEX, cache_control="no-store")
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Not found."})

        def do_PATCH(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            match = _SESSION_PATH_RE.match(parsed.path)
            if not match:
                self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Not found."})
                return

            session_id = int(match.group(1))
            try:
                body = self._read_json_body()
            except (ValueError, UnicodeDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"detail": "Invalid JSON body."})
                return

            new_state = body.get("state")
            if new_state not in ALLOWED_STATES:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"detail": f"Invalid state '{new_state}'. Allowed: {', '.join(ALLOWED_STATES)}."},
                )
                return

            with AccountabilityDB(db_path) as db:
                updated = db.update_session_state(session_id, new_state)
            if not updated:
                self._send_json(HTTPStatus.NOT_FOUND, {"detail": f"Session {session_id} not found."})
                return

            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "id": session_id, "state": new_state, "source": "manual"},
            )

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            match = _SESSION_PATH_RE.match(parsed.path)
            if not match:
                self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Not found."})
                return

            session_id = int(match.group(1))
            with AccountabilityDB(db_path) as db:
                deleted = db.delete_session(session_id)
            if not deleted:
                self._send_json(HTTPStatus.NOT_FOUND, {"detail": f"Session {session_id} not found."})
                return

            self._send_json(HTTPStatus.OK, {"ok": True, "id": session_id})

    return DashboardHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    db_path: Path = DEFAULT_DB_PATH,
    static_dir: Path = DIST_DIR,
    preview_hub: LivePreviewHub | None = None,
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(db_path, static_dir, preview_hub=preview_hub))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local Accountability web dashboard.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Path to SQLite DB.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (local-only by default).")
    parser.add_argument("--port", type=int, default=8765, help="Port to serve dashboard on.")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser tab.")
    args = parser.parse_args()

    if not (DIST_DIR / "index.html").is_file():
        print(
            "[WARN] Built shadcn dashboard not found at dashboard/dist. "
            "Run `cd dashboard && npm install && npm run build` for the shadcn UI."
        )

    server = create_server(host=args.host, port=args.port, db_path=args.db)
    url = f"http://{args.host}:{server.server_port}"
    print(f"Accountability Dashboard running at {url} (db={args.db}). Press Ctrl+C to stop.")
    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

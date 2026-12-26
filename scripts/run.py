"""Single launcher: runs the headless webcam tracker and serves/opens the local dashboard."""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from accountability.db import DEFAULT_DB_PATH
from accountability.preview import LivePreviewHub
from accountability.zones import DEFAULT_ZONES_PATH
from scripts.dashboard import DIST_DIR, create_server
from scripts.track import DEFAULT_REF_PATH, run_tracker


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the headless Accountability tracker and open the local dashboard."
    )
    parser.add_argument("--zones", type=Path, default=DEFAULT_ZONES_PATH, help="Path to zones JSON.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Path to SQLite DB.")
    parser.add_argument("--camera", type=int, default=None, help="Override camera index from zones.json.")
    parser.add_argument(
        "--backend",
        choices=["auto", "dshow", "msmf", "any"],
        default="auto",
        help="OpenCV capture backend.",
    )
    parser.add_argument("--interval", type=float, default=3.0, help="Seconds between detections.")
    parser.add_argument(
        "--confirm-count",
        type=int,
        default=3,
        help="Consecutive matching samples needed before switching state.",
    )
    parser.add_argument(
        "--outside-state",
        default=None,
        help="Override state name when no zone matches (e.g. 'away' or 'room_other').",
    )
    parser.add_argument(
        "--idle-conf",
        type=float,
        default=None,
        help="Override confidence threshold for the 'idle' zone.",
    )
    parser.add_argument(
        "--crop-zones",
        default="idle",
        help="Comma-separated zones to also run zoomed ROI detection on (empty to disable).",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_REF_PATH,
        help="Optional empty-room reference image for idle occupancy fallback.",
    )
    parser.add_argument(
        "--idle-occ-threshold",
        type=float,
        default=0.18,
        help="Normalized diff fraction above which an empty-zone fallback counts as 'idle'.",
    )
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="Ultralytics YOLO model (e.g. yolo11n.pt or yolo11s.pt).",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference resolution.")
    parser.add_argument(
        "--log-observations",
        action="store_true",
        help="Also store every raw poll in the observations table.",
    )
    parser.add_argument("--preview-fps", type=float, default=15.0, help="Target FPS for live dashboard preview.")
    parser.add_argument("--preview-width", type=int, default=640, help="Width (px) for live dashboard preview.")
    parser.add_argument("--host", default="127.0.0.1", help="Dashboard bind address.")
    parser.add_argument("--port", type=int, default=8765, help="Dashboard port.")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser tab.")
    args = parser.parse_args()

    if not args.zones.exists():
        raise SystemExit(
            f"Zone config not found at '{args.zones}'. "
            "Run `python scripts/calibrate.py --camera 0` first."
        )

    if not (DIST_DIR / "index.html").is_file():
        print(
            "[WARN] Built shadcn dashboard not found at dashboard/dist. "
            "Run `cd dashboard; npm install; npm run build; cd ..` for the shadcn UI."
        )

    preview_hub = LivePreviewHub(fps=args.preview_fps, target_width=args.preview_width)
    try:
        server = create_server(
            host=args.host,
            port=args.port,
            db_path=args.db,
            preview_hub=preview_hub,
        )
    except OSError as exc:
        raise SystemExit(
            f"Could not start dashboard on {args.host}:{args.port} ({exc}). "
            "Close the existing instance or pass --port 8766."
        ) from exc

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    url = f"http://{args.host}:{server.server_port}"
    print(f"Dashboard running at {url}")
    if not args.no_open:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()

    try:
        run_tracker(
            zones_path=args.zones,
            db_path=args.db,
            camera=args.camera,
            backend=args.backend,
            interval=args.interval,
            confirm_count=args.confirm_count,
            outside_state=args.outside_state,
            idle_conf=args.idle_conf,
            crop_zones_spec=args.crop_zones,
            reference_path=args.reference,
            idle_occ_threshold=args.idle_occ_threshold,
            model_name=args.model,
            imgsz=args.imgsz,
            preview=False,
            preview_hub=preview_hub,
            log_observations=args.log_observations,
        )
    finally:
        preview_hub.close()
        server.shutdown()
        server.server_close()
        print("Dashboard stopped.")


if __name__ == "__main__":
    main()

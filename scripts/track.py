"""Continuous local webcam tracker logging active / idle / away sessions to SQLite."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from accountability.camera import Camera
from accountability.db import DEFAULT_DB_PATH, AccountabilityDB
from accountability.detector import PersonDetector
from accountability.occupancy import (
    ZoneOccupancyRef,
    merge_detections,
    polygon_bbox,
    zones_overlap_warning,
)
from accountability.preview import LivePreviewHub, PreviewOverlayState
from accountability.state_machine import StateDebouncer
from accountability.zones import (
    DEFAULT_ZONES_PATH,
    Detection,
    ZoneConfig,
    classify_frame,
)


ZONE_COLORS_BGR = {
    "active": (255, 190, 0),
    "idle": (0, 165, 255),
    "away": (140, 140, 140),
    "room_other": (120, 220, 80),
}
DEFAULT_REF_PATH = Path("data/reference_frame.png")


def format_duration(seconds: float) -> str:
    total = int(round(max(0.0, seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def print_daily_summary(db: AccountabilityDB) -> None:
    totals = db.get_daily_totals()
    today = datetime.now().astimezone().date().isoformat()
    print(f"\n=== Today ({today}) ===")
    if not totals:
        print("No sessions recorded yet.")
        return
    grand_total = sum(totals.values())
    for state, secs in sorted(totals.items(), key=lambda kv: kv[1], reverse=True):
        pct = (secs / grand_total * 100.0) if grand_total > 0 else 0.0
        print(f"  {state:<12} {format_duration(secs):>10}  ({pct:5.1f}%)")
    print(f"  {'TOTAL':<12} {format_duration(grand_total):>10}")


def draw_preview(
    frame: np.ndarray,
    config: ZoneConfig,
    detections: list[Detection],
    winning_det: Detection | None,
    raw_state: str,
    raw_source: str,
    idle_occ: float | None,
    idle_occ_threshold: float,
    debouncer: StateDebouncer,
    now: datetime,
) -> np.ndarray:
    h, w = frame.shape[:2]
    canvas = frame.copy()
    overlay = frame.copy()

    # Draw calibrated polygons
    for name, pts_norm in config.zones.items():
        color = ZONE_COLORS_BGR.get(name, (180, 180, 180))
        pts_px = np.array(
            [[int(round(px * w)), int(round(py * h))] for px, py in pts_norm],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [pts_px], color)
        cv2.polylines(canvas, [pts_px], isClosed=True, color=color, thickness=2)
        cv2.putText(
            canvas,
            f"{name} (conf>={config.threshold_for(name):.2f})",
            (int(pts_px[0][0]), max(24, int(pts_px[0][1]) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)

    # Draw detections and torso anchors (including low-confidence candidates in muted gray)
    for det in detections:
        x1, y1, x2, y2 = det.to_pixels(w, h)
        is_winner = det == winning_det
        below_min = det.confidence < config.min_confidence
        if is_winner:
            box_color = (80, 255, 80)
        elif below_min:
            box_color = (110, 110, 180)
        else:
            box_color = (170, 170, 170)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2 if is_winner else 1)
        ax = int(round(det.anchor[0] * w))
        ay = int(round(det.anchor[1] * h))
        cv2.circle(canvas, (ax, ay), 6 if is_winner else 4, box_color, -1)
        cv2.putText(
            canvas,
            f"person {det.confidence:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            box_color,
            1,
            cv2.LINE_AA,
        )

    # Draw HUD bar
    confirmed = debouncer.current_state or "..."
    elapsed = (
        format_duration((now - debouncer.current_started_at).total_seconds())
        if debouncer.current_started_at
        else "0m 00s"
    )
    pending = (
        f"  |  pending: {debouncer.pending_state} ({debouncer.pending_count}/{debouncer.confirm_count})"
        if debouncer.pending_state
        else ""
    )
    if idle_occ is None:
        idle_hud = "idle_occ: off (press E while idle zone empty)"
    else:
        idle_hud = f"idle_occ: {idle_occ:.2f} (thr {idle_occ_threshold:.2f})"

    hud = canvas.copy()
    cv2.rectangle(hud, (0, 0), (w, 58), (20, 20, 20), -1)
    cv2.addWeighted(hud, 0.74, canvas, 0.26, 0, canvas)
    state_color = ZONE_COLORS_BGR.get(confirmed, (240, 240, 240))
    cv2.putText(
        canvas,
        f"STATE: {confirmed.upper()} ({elapsed})  |  raw: {raw_state} [{raw_source}]{pending}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        state_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"{idle_hud}  |  E save empty-idle ref  |  Q/ESC quit",
        (12, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )
    return canvas


def run_tracker(
    *,
    zones_path: Path = DEFAULT_ZONES_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    camera: int | None = None,
    backend: str = "auto",
    interval: float = 3.0,
    confirm_count: int = 3,
    outside_state: str | None = None,
    idle_conf: float | None = None,
    crop_zones_spec: str = "idle",
    reference_path: Path = DEFAULT_REF_PATH,
    idle_occ_threshold: float = 0.18,
    model_name: str = "yolo11n.pt",
    imgsz: int = 640,
    preview: bool = False,
    preview_hub: LivePreviewHub | None = None,
    log_observations: bool = False,
) -> None:
    """Run the webcam zone tracker loop until interrupted."""
    config = ZoneConfig.load(zones_path)
    if outside_state is not None:
        config.outside_state = outside_state
    if idle_conf is not None:
        config.confidence_thresholds["idle"] = idle_conf

    for a, b, frac in zones_overlap_warning(config.zones):
        if frac >= 0.08:
            print(
                f"[WARN] Zones '{a}' and '{b}' overlap by ~{frac * 100:.0f}% of the smaller zone. "
                "Consider tightening them with calibrate.py if classifications bounce."
            )

    crop_zones = [z.strip() for z in crop_zones_spec.split(",") if z.strip() and z.strip() in config.zones]
    idle_ref: ZoneOccupancyRef | None = None
    if "idle" in config.zones:
        idle_ref = ZoneOccupancyRef.from_file(reference_path, config.zones["idle"])
        if idle_ref is not None:
            print(f"Loaded empty-idle occupancy reference from {reference_path} (thr={idle_occ_threshold:.2f}).")

    camera_index = camera if camera is not None else config.camera_index
    debouncer = StateDebouncer(confirm_count=confirm_count)
    detector = PersonDetector(model_name=model_name, imgsz=imgsz)

    # Display boxes slightly below the active threshold in preview so tuning is easy.
    detect_floor = (
        max(0.05, min(config.min_confidence, 0.10))
        if (preview or preview_hub is not None)
        else config.min_confidence
    )

    win_name = "Accountability - Zone Tracker"
    if preview:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    print(
        f"Tracking zones {list(config.zones.keys())} (outside='{config.outside_state}', "
        f"crop={crop_zones or 'none'}, model={model_name}) every {interval:.1f}s "
        f"(confirm={confirm_count}). Press Ctrl+C to stop."
    )

    try:
        with AccountabilityDB(db_path) as db, Camera(
            index=camera_index,
            backend=backend,
            width=config.resolution[0],
            height=config.resolution[1],
        ) as cam:
            print(f"Opened camera {camera_index} via {cam.backend_name} at {cam.resolution[0]}x{cam.resolution[1]}.")
            closed_stale = db.close_open_sessions(datetime.now().astimezone())
            if closed_stale:
                print(f"Closed {closed_stale} stale session(s) from a previous run.")

            cam_lock = threading.Lock()
            latest_frame_lock = threading.Lock()
            latest_frame: np.ndarray | None = None
            latest_frame_ts = 0.0
            stop_capture = threading.Event()
            capture_thread: threading.Thread | None = None

            if preview_hub is not None:
                preview_hub.set_overlay_state(
                    PreviewOverlayState(
                        config=config,
                        detections=(),
                        winning_det=None,
                        raw_state=config.outside_state,
                        raw_source="init",
                        confirmed_state=debouncer.current_state,
                        idle_occ=None,
                        idle_occ_threshold=idle_occ_threshold,
                        confirm_count=confirm_count,
                    )
                )

                def _live_capture_loop() -> None:
                    nonlocal latest_frame, latest_frame_ts
                    was_active = False
                    while not stop_capture.is_set() and not preview_hub.is_closed:
                        if not preview_hub.wait_for_clients(timeout=0.3):
                            was_active = False
                            continue
                        t0 = time.monotonic()
                        flush = 1 if not was_active else 0
                        was_active = True
                        try:
                            with cam_lock:
                                captured = cam.read(flush_frames=flush)
                        except RuntimeError:
                            stop_capture.wait(0.05)
                            continue
                        with latest_frame_lock:
                            latest_frame = captured
                            latest_frame_ts = time.monotonic()
                        preview_hub.publish_frame(captured)
                        rem = preview_hub.frame_interval - (time.monotonic() - t0)
                        if rem > 0:
                            stop_capture.wait(rem)

                capture_thread = threading.Thread(
                    target=_live_capture_loop, name="live-preview-capture", daemon=True
                )
                capture_thread.start()

            try:
                while True:
                    loop_start = time.monotonic()
                    now = datetime.now().astimezone()

                    frame: np.ndarray | None = None
                    if preview_hub is not None:
                        with latest_frame_lock:
                            if latest_frame is not None and (time.monotonic() - latest_frame_ts) < 0.25:
                                frame = latest_frame.copy()
                    if frame is None:
                        with cam_lock:
                            frame = cam.read(flush_frames=1 if interval >= 1.0 else 0)
                    detections = detector.detect(frame, min_confidence=detect_floor)

                    # Zoomed ROI pass improves detection for horizontal/blanketed people far from center.
                    for zone_name in crop_zones:
                        roi_box = polygon_bbox(config.zones[zone_name], pad=0.06)
                        roi_dets = detector.detect(frame, min_confidence=detect_floor, roi=roi_box)
                        detections = merge_detections(detections, roi_dets)

                    raw_state, winning_det = classify_frame(detections, config)
                    raw_source = "yolo" if winning_det is not None else "none"

                    idle_occ: float | None = None
                    if idle_ref is not None:
                        idle_occ = idle_ref.change_score(frame)
                        if (
                            raw_state == config.outside_state
                            and idle_occ >= idle_occ_threshold
                        ):
                            raw_state = "idle"
                            raw_source = f"occ:{idle_occ:.2f}"

                    transition = debouncer.update(raw_state, now)

                    if preview_hub is not None:
                        preview_hub.set_overlay_state(
                            PreviewOverlayState(
                                config=config,
                                detections=tuple(detections),
                                winning_det=winning_det,
                                raw_state=raw_state,
                                raw_source=raw_source,
                                confirmed_state=debouncer.current_state,
                                idle_occ=idle_occ,
                                idle_occ_threshold=idle_occ_threshold,
                                pending_state=debouncer.pending_state,
                                pending_count=debouncer.pending_count,
                                confirm_count=debouncer.confirm_count,
                                updated_at=now,
                            )
                        )

                    if transition is not None:
                        db.start_session(transition.new_state, now)
                        stamp = now.strftime("%H:%M:%S")
                        if transition.previous_state is None:
                            print(f"[{stamp}] started -> {transition.new_state} [{raw_source}]")
                        else:
                            prev_dur = (
                                format_duration((now - transition.previous_started_at).total_seconds())
                                if transition.previous_started_at
                                else "?"
                            )
                            print(
                                f"[{stamp}] {transition.previous_state} -> {transition.new_state} "
                                f"[{raw_source}] (prev lasted {prev_dur})"
                            )

                    if log_observations:
                        db.log_observation(
                            ts=now,
                            raw_state=raw_state,
                            confirmed_state=debouncer.current_state or raw_state,
                            confidence=winning_det.confidence if winning_det else idle_occ,
                            anchor=winning_det.anchor if winning_det else None,
                        )

                    if preview:
                        preview_img = draw_preview(
                            frame,
                            config,
                            detections,
                            winning_det,
                            raw_state,
                            raw_source,
                            idle_occ,
                            idle_occ_threshold,
                            debouncer,
                            now,
                        )
                        cv2.imshow(win_name, preview_img)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            break
                        if key == ord("e") and "idle" in config.zones:
                            reference_path.parent.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(reference_path), frame)
                            idle_ref = ZoneOccupancyRef(frame, config.zones["idle"])
                            print(f"Saved empty-idle reference to {reference_path}")

                    elapsed = time.monotonic() - loop_start
                    remaining = max(0.0, interval - elapsed)
                    if preview:
                        deadline = time.monotonic() + remaining
                        while time.monotonic() < deadline:
                            key = cv2.waitKey(50) & 0xFF
                            if key in (ord("q"), 27):
                                raise KeyboardInterrupt
                            if key == ord("e") and "idle" in config.zones:
                                reference_path.parent.mkdir(parents=True, exist_ok=True)
                                cv2.imwrite(str(reference_path), frame)
                                idle_ref = ZoneOccupancyRef(frame, config.zones["idle"])
                                print(f"Saved empty-idle reference to {reference_path}")
                                break
                    elif remaining > 0:
                        time.sleep(remaining)
            except KeyboardInterrupt:
                print("\nStopping tracker...")
            finally:
                stop_capture.set()
                if preview_hub is not None:
                    preview_hub.close()
                if capture_thread is not None:
                    capture_thread.join(timeout=2.0)
                db.close_open_sessions(datetime.now().astimezone())
                print_daily_summary(db)
    finally:
        if preview:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Track active/idle/away time using a fixed webcam.")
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
        help="Override confidence threshold for the 'idle' zone (e.g. 0.12).",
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
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics YOLO model (try yolo11s.pt for better idle accuracy).")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference resolution.")
    parser.add_argument("--preview", action="store_true", help="Show live debug window.")
    parser.add_argument(
        "--log-observations",
        action="store_true",
        help="Also store every raw poll in the observations table.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print today's time totals from SQLite and exit.",
    )
    args = parser.parse_args()

    if args.summary:
        with AccountabilityDB(args.db) as db:
            print_daily_summary(db)
        return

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
        preview=args.preview,
        log_observations=args.log_observations,
    )


if __name__ == "__main__":
    main()

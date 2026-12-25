"""Interactive OpenCV tool to mark normalized polygon zones on a fixed webcam view."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from accountability.camera import Camera
from accountability.zones import (
    DEFAULT_CONF_THRESHOLDS,
    DEFAULT_ZONES_PATH,
    Point,
    ZoneConfig,
)


ZONE_COLORS_BGR = [
    (255, 190, 0),    # cyan-ish blue (active)
    (0, 165, 255),    # amber/orange (idle)
    (120, 220, 80),   # green
    (210, 100, 255),  # violet
    (80, 110, 255),   # coral
]


def _color_for(idx: int) -> tuple[int, int, int]:
    return ZONE_COLORS_BGR[idx % len(ZONE_COLORS_BGR)]


class CalibrationUI:
    def __init__(
        self,
        zone_names: list[str],
        existing: ZoneConfig | None = None,
    ) -> None:
        self.zone_names = zone_names
        self.active_idx = 0
        self.polygons: dict[str, list[Point]] = {
            name: list(existing.zones.get(name, [])) if existing else []
            for name in zone_names
        }
        self.frame_w = 1
        self.frame_h = 1
        self.frozen = False

    @property
    def active_zone(self) -> str:
        return self.zone_names[self.active_idx]

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if not self.frozen:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            nx = max(0.0, min(1.0, x / max(1, self.frame_w)))
            ny = max(0.0, min(1.0, y / max(1, self.frame_h)))
            self.polygons[self.active_zone].append((nx, ny))
        elif event == cv2.EVENT_RBUTTONDOWN:
            pts = self.polygons[self.active_zone]
            if pts:
                pts.pop()

    def render(self, frame: np.ndarray) -> np.ndarray:
        self.frame_h, self.frame_w = frame.shape[:2]
        canvas = frame.copy()
        overlay = frame.copy()

        # Draw polygons
        for idx, name in enumerate(self.zone_names):
            pts_norm = self.polygons[name]
            if not pts_norm:
                continue
            color = _color_for(idx)
            pts_px = np.array(
                [[int(round(px * self.frame_w)), int(round(py * self.frame_h))] for px, py in pts_norm],
                dtype=np.int32,
            )
            if len(pts_px) >= 3:
                cv2.fillPoly(overlay, [pts_px], color)
                cv2.polylines(canvas, [pts_px], isClosed=True, color=color, thickness=2)
            elif len(pts_px) == 2:
                cv2.line(canvas, tuple(pts_px[0]), tuple(pts_px[1]), color, 2)

            for px, py in pts_px:
                cv2.circle(canvas, (int(px), int(py)), 5, color, -1)
                cv2.circle(canvas, (int(px), int(py)), 6, (255, 255, 255), 1)

            label_x, label_y = int(pts_px[0][0]), max(22, int(pts_px[0][1]) - 8)
            cv2.putText(
                canvas,
                f"{name} ({len(pts_norm)} pts)",
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)

        # Draw HUD banner
        hud_h = 58
        hud = canvas.copy()
        cv2.rectangle(hud, (0, 0), (self.frame_w, hud_h), (20, 20, 20), -1)
        cv2.addWeighted(hud, 0.72, canvas, 0.28, 0, canvas)

        if not self.frozen:
            line1 = "LIVE VIEW: Position camera, then press [SPACE] to capture a calibration frame."
            line2 = "[Q/ESC] Quit"
        else:
            zone_status = "  |  ".join(
                f"[{i + 1}] {name}: {len(self.polygons[name])}pt"
                + (" *" if i == self.active_idx else "")
                for i, name in enumerate(self.zone_names)
            )
            line1 = f"ACTIVE: {self.active_zone}   ({zone_status})"
            line2 = "L-Click add  R-Click/U undo  C clear  Tab/N next zone  R retake  S/Enter save  Q quit"

        cv2.putText(canvas, line1, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 220, 255), 1, cv2.LINE_AA)
        return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate active/idle polygon zones on a static webcam.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (run list_cameras.py to check).")
    parser.add_argument(
        "--backend",
        choices=["auto", "dshow", "msmf", "any"],
        default="auto",
        help="OpenCV capture backend.",
    )
    parser.add_argument("--width", type=int, default=1280, help="Preferred frame width.")
    parser.add_argument("--height", type=int, default=720, help="Preferred frame height.")
    parser.add_argument(
        "--zones",
        default="active,idle",
        help="Comma-separated zone names to calibrate (default: active,idle).",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_ZONES_PATH, help="Output zones JSON path.")
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Immediately freeze the first frame instead of starting in live view.",
    )
    parser.add_argument(
        "--save-reference",
        action="store_true",
        help="Also save data/reference_frame.png locally (gitignored).",
    )
    args = parser.parse_args()

    zone_names = [z.strip() for z in args.zones.split(",") if z.strip()]
    if not zone_names:
        raise SystemExit("Provide at least one zone name via --zones.")

    existing: ZoneConfig | None = None
    if args.output.exists():
        try:
            existing = ZoneConfig.load(args.output)
            print(f"Loaded existing zones from {args.output} (press C to clear a zone if redrawing).")
        except (OSError, ValueError) as exc:
            print(f"Ignoring unreadable existing config ({exc}).")

    ui = CalibrationUI(zone_names=zone_names, existing=existing)
    win_name = "Accountability - Zone Calibration"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, ui.on_mouse)

    try:
        with Camera(
            index=args.camera,
            backend=args.backend,
            width=args.width,
            height=args.height,
        ) as cam:
            res = cam.resolution
            print(f"Opened camera {args.camera} via {cam.backend_name} at {res[0]}x{res[1]}.")
            frozen_frame: np.ndarray | None = None

            if args.freeze:
                frozen_frame = cam.read(flush_frames=2)
                ui.frozen = True

            while True:
                if not ui.frozen:
                    frame = cam.read()
                else:
                    assert frozen_frame is not None
                    frame = frozen_frame

                display = ui.render(frame)
                cv2.imshow(win_name, display)
                key = cv2.waitKey(30) & 0xFF

                if key in (ord("q"), 27):  # q or Esc
                    print("Exited without saving.")
                    break

                if not ui.frozen:
                    if key == ord(" "):
                        frozen_frame = frame.copy()
                        ui.frozen = True
                    continue

                if key == ord("r"):
                    ui.frozen = False
                    frozen_frame = None
                elif key == ord("u"):
                    pts = ui.polygons[ui.active_zone]
                    if pts:
                        pts.pop()
                elif key == ord("c"):
                    ui.polygons[ui.active_zone].clear()
                elif key in (ord("n"), 9):  # n or Tab
                    ui.active_idx = (ui.active_idx + 1) % len(ui.zone_names)
                elif ord("1") <= key <= ord("9"):
                    idx = key - ord("1")
                    if idx < len(ui.zone_names):
                        ui.active_idx = idx
                elif key in (ord("s"), 13):  # s or Enter
                    incomplete = [name for name, pts in ui.polygons.items() if len(pts) < 3]
                    if incomplete:
                        print(
                            f"Each zone needs at least 3 points before saving. Incomplete: {', '.join(incomplete)}"
                        )
                        continue

                    thresholds = (
                        dict(existing.confidence_thresholds)
                        if existing is not None
                        else dict(DEFAULT_CONF_THRESHOLDS)
                    )
                    config = ZoneConfig(
                        zones=ui.polygons,
                        camera_index=args.camera,
                        resolution=res,
                        confidence_thresholds=thresholds,
                        outside_state=existing.outside_state if existing else "away",
                    )
                    config.save(args.output)
                    print(f"Saved zones to {args.output}")

                    if args.save_reference and frozen_frame is not None:
                        ref_path = args.output.parent / "reference_frame.png"
                        ref_path.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(ref_path), frozen_frame)
                        print(f"Saved local reference frame to {ref_path}")
                    break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

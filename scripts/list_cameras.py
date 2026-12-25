"""Probe local camera indices on Windows to find your Logitech webcam."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from accountability.camera import Camera


def main() -> None:
    parser = argparse.ArgumentParser(description="List working webcam indices.")
    parser.add_argument("--max-index", type=int, default=5, help="Highest camera index to test.")
    parser.add_argument(
        "--backend",
        choices=["auto", "dshow", "msmf", "any"],
        default="auto",
        help="OpenCV capture backend (defaults to DirectShow first on Windows).",
    )
    args = parser.parse_args()

    found = 0
    for idx in range(args.max_index + 1):
        try:
            with Camera(index=idx, backend=args.backend, width=1280, height=720, warmup_frames=2) as cam:
                w, h = cam.resolution
                print(f"[OK] index={idx}  backend={cam.backend_name}  resolution={w}x{h}")
                found += 1
        except RuntimeError:
            pass

    if found == 0:
        print("No working cameras found. Close apps using the webcam (Zoom/Discord/OBS) and retry.")
        sys.exit(1)


if __name__ == "__main__":
    main()

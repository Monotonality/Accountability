"""Normalized polygon zone storage and person-to-zone matching."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


Point = tuple[float, float]
Polygon = list[Point]

DEFAULT_ZONES_PATH = Path("data/zones.json")
DEFAULT_CONF_THRESHOLDS = {
    "default": 0.40,
    "idle": 0.18,
}


@dataclass(frozen=True)
class Detection:
    """Person bounding box with normalized [0.0, 1.0] coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    @property
    def anchor(self) -> Point:
        """Upper-center torso anchor (works better than feet behind desks or blankets)."""
        cx = (self.x1 + self.x2) / 2.0
        ay = self.y1 + 0.35 * (self.y2 - self.y1)
        return (cx, ay)

    @property
    def center(self) -> Point:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        return (
            int(round(self.x1 * width)),
            int(round(self.y1 * height)),
            int(round(self.x2 * width)),
            int(round(self.y2 * height)),
        )


@dataclass
class ZoneConfig:
    """Saved calibration configuration for a fixed camera setup."""

    zones: dict[str, Polygon]
    camera_index: int = 0
    resolution: tuple[int, int] = (1280, 720)
    confidence_thresholds: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CONF_THRESHOLDS)
    )
    outside_state: str = "away"
    version: int = 1

    def threshold_for(self, zone_name: str) -> float:
        return float(
            self.confidence_thresholds.get(
                zone_name, self.confidence_thresholds.get("default", 0.40)
            )
        )

    @property
    def min_confidence(self) -> float:
        if not self.zones:
            return float(self.confidence_thresholds.get("default", 0.40))
        return min(self.threshold_for(name) for name in self.zones)

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "camera_index": self.camera_index,
            "resolution": [self.resolution[0], self.resolution[1]],
            "outside_state": self.outside_state,
            "confidence_thresholds": self.confidence_thresholds,
            "zones": {
                name: [[round(x, 5), round(y, 5)] for x, y in pts]
                for name, pts in self.zones.items()
            },
        }

    def save(self, path: Path = DEFAULT_ZONES_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_ZONES_PATH) -> ZoneConfig:
        if not path.exists():
            raise FileNotFoundError(
                f"Zone config not found at '{path}'. Run `python scripts/calibrate.py` first."
            )
        raw = json.loads(path.read_text(encoding="utf-8"))
        zones = {
            name: [(float(x), float(y)) for x, y in pts]
            for name, pts in raw.get("zones", {}).items()
            if len(pts) >= 3
        }
        if not zones:
            raise ValueError(f"No valid polygons (3+ points) found in '{path}'.")

        res_raw = raw.get("resolution", [1280, 720])
        resolution = (int(res_raw[0]), int(res_raw[1]))
        thresholds = dict(DEFAULT_CONF_THRESHOLDS)
        thresholds.update(
            {k: float(v) for k, v in raw.get("confidence_thresholds", {}).items()}
        )
        return cls(
            zones=zones,
            camera_index=int(raw.get("camera_index", 0)),
            resolution=resolution,
            confidence_thresholds=thresholds,
            outside_state=str(raw.get("outside_state", "away")),
            version=int(raw.get("version", 1)),
        )


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    """Ray-casting point-in-polygon check (pure Python, works on normalized coords)."""
    n = len(polygon)
    if n < 3:
        return False

    x, y = point
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        # Treat exact vertex/edge horizontal spans carefully to avoid divide-by-zero.
        if (yi > y) != (yj > y):
            x_intersect = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_intersect:
                inside = not inside
        j = i
    return inside


def box_overlap_fraction(det: Detection, polygon: Polygon, grid: int = 5) -> float:
    """Estimate fraction of a detection box falling inside a polygon using a small grid."""
    if grid < 1:
        return 0.0
    width = det.x2 - det.x1
    height = det.y2 - det.y1
    if width <= 0 or height <= 0:
        return 0.0

    hits = 0
    total = grid * grid
    for gx in range(grid):
        px = det.x1 + (gx + 0.5) / grid * width
        for gy in range(grid):
            py = det.y1 + (gy + 0.5) / grid * height
            if point_in_polygon((px, py), polygon):
                hits += 1
    return hits / total


def match_detection_to_zone(
    det: Detection, config: ZoneConfig, min_overlap: float = 0.25
) -> tuple[str | None, float]:
    """Return (zone_name, score) for a single detection, or (None, 0.0) if outside."""
    anchor = det.anchor

    # 1) Prefer zones that contain the torso anchor and pass that zone's threshold.
    anchor_matches: list[tuple[str, float]] = []
    for name, polygon in config.zones.items():
        if det.confidence < config.threshold_for(name):
            continue
        if point_in_polygon(anchor, polygon):
            overlap = box_overlap_fraction(det, polygon)
            anchor_matches.append((name, overlap))

    if anchor_matches:
        anchor_matches.sort(key=lambda item: item[1], reverse=True)
        return anchor_matches[0]

    # 2) Fallback: pick highest box overlap if at least min_overlap lies in a zone.
    best_name: str | None = None
    best_overlap = 0.0
    for name, polygon in config.zones.items():
        if det.confidence < config.threshold_for(name):
            continue
        overlap = box_overlap_fraction(det, polygon)
        if overlap >= min_overlap and overlap > best_overlap:
            best_name = name
            best_overlap = overlap

    return (best_name, best_overlap)


def classify_frame(
    detections: list[Detection], config: ZoneConfig, priority: tuple[str, ...] = ("active", "idle")
) -> tuple[str, Detection | None]:
    """Classify a frame into a single state from all person detections.

    Returns (state, winning_detection).
    """
    candidates: list[tuple[str, float, Detection]] = []
    fallback_person: Detection | None = None
    default_thresh = config.threshold_for("default")

    for det in detections:
        if det.confidence >= default_thresh:
            if fallback_person is None or det.confidence > fallback_person.confidence:
                fallback_person = det

        zone_name, overlap = match_detection_to_zone(det, config)
        if zone_name is not None:
            candidates.append((zone_name, overlap, det))

    if not candidates:
        if fallback_person is not None and config.outside_state != "away":
            return (config.outside_state, fallback_person)
        return (config.outside_state, None)

    def sort_key(item: tuple[str, float, Detection]) -> tuple[float, float, int]:
        name, overlap, det = item
        prio = -priority.index(name) if name in priority else -len(priority)
        return (overlap, det.confidence, prio)

    candidates.sort(key=sort_key, reverse=True)
    zone_name, _overlap, winning_det = candidates[0]
    return (zone_name, winning_det)

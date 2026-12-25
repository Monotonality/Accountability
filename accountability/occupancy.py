"""Lighting-normalized empty-zone occupancy fallback for blanketed/lying-down poses."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from accountability.zones import Polygon


def polygon_bbox(polygon: Polygon, pad: float = 0.06) -> tuple[float, float, float, float]:
    """Return padded normalized (x1, y1, x2, y2) bounding box for a polygon."""
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return (
        max(0.0, min(xs) - pad),
        max(0.0, min(ys) - pad),
        min(1.0, max(xs) + pad),
        min(1.0, max(ys) + pad),
    )


def zones_overlap_warning(zones: dict[str, Polygon], grid: int = 40) -> list[tuple[str, str, float]]:
    """Return pairs of overlapping zones with approximate fraction of the smaller zone covered."""
    from accountability.zones import point_in_polygon

    names = list(zones.keys())
    overlaps: list[tuple[str, str, float]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pa, pb = zones[a], zones[b]
            count_a = 0
            count_b = 0
            count_both = 0
            for gx in range(grid):
                px = (gx + 0.5) / grid
                for gy in range(grid):
                    py = (gy + 0.5) / grid
                    in_a = point_in_polygon((px, py), pa)
                    in_b = point_in_polygon((px, py), pb)
                    if in_a:
                        count_a += 1
                    if in_b:
                        count_b += 1
                    if in_a and in_b:
                        count_both += 1
            denom = min(count_a, count_b)
            if count_both > 0 and denom > 0:
                overlaps.append((a, b, count_both / denom))
    return overlaps


def _polygon_mask(polygon: Polygon, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.array(
        [[int(round(px * width)), int(round(py * height))] for px, py in polygon],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [pts], 255)
    return mask


class ZoneOccupancyRef:
    """Compares a zone against a saved empty-room frame with brightness normalization."""

    def __init__(self, reference_frame: np.ndarray, polygon: Polygon, work_width: int = 320) -> None:
        self.polygon = polygon
        self.work_width = work_width
        h, w = reference_frame.shape[:2]
        self.work_height = max(1, int(round(h * (work_width / max(1, w)))))
        self.mask = _polygon_mask(polygon, self.work_width, self.work_height) > 0
        self.ref_gray = self._preprocess(reference_frame)

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame, (self.work_width, self.work_height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
        if np.any(self.mask):
            vals = gray[self.mask]
            mean = float(vals.mean())
            std = float(vals.std())
            # Zero-mean, unit-ish scale inside the zone to dampen room lighting shifts.
            gray = (gray - mean) / max(std, 12.0) * 25.0
        return gray

    def change_score(self, frame: np.ndarray, pixel_delta: float = 22.0) -> float:
        """Return fraction [0.0, 1.0] of masked zone pixels changed relative to empty reference."""
        if not np.any(self.mask):
            return 0.0
        cur = self._preprocess(frame)
        diff = np.abs(cur[self.mask] - self.ref_gray[self.mask])
        changed = np.count_nonzero(diff >= pixel_delta)
        return float(changed) / float(diff.size)

    @classmethod
    def from_file(cls, path: Path, polygon: Polygon) -> ZoneOccupancyRef | None:
        if not path.exists():
            return None
        img = cv2.imread(str(path))
        if img is None:
            return None
        return cls(img, polygon)


def merge_detections(
    base: list, extra: list, iou_threshold: float = 0.55
) -> list:
    """Combine full-frame and ROI-crop detections, dropping near-duplicates (keeping higher conf)."""
    combined = sorted(base + extra, key=lambda d: d.confidence, reverse=True)
    kept: list = []
    for cand in combined:
        duplicate = False
        for existing in kept:
            ix1 = max(cand.x1, existing.x1)
            iy1 = max(cand.y1, existing.y1)
            ix2 = min(cand.x2, existing.x2)
            iy2 = min(cand.y2, existing.y2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            area_c = max(0.0, cand.x2 - cand.x1) * max(0.0, cand.y2 - cand.y1)
            area_e = max(0.0, existing.x2 - existing.x1) * max(0.0, existing.y2 - existing.y1)
            union = area_c + area_e - inter
            if union > 0.0 and (inter / union) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept

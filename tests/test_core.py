"""Unit tests for zone geometry, debouncing, and SQLite session storage."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from accountability.db import AccountabilityDB
from accountability.occupancy import (
    ZoneOccupancyRef,
    merge_detections,
    polygon_bbox,
    zones_overlap_warning,
)
from accountability.state_machine import StateDebouncer
from accountability.zones import (
    Detection,
    ZoneConfig,
    classify_frame,
    point_in_polygon,
)


ACTIVE_POLY = [(0.05, 0.20), (0.45, 0.20), (0.45, 0.85), (0.05, 0.85)]
IDLE_POLY = [(0.55, 0.25), (0.95, 0.25), (0.95, 0.90), (0.55, 0.90)]


class ZoneGeometryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = ZoneConfig(
            zones={"active": ACTIVE_POLY, "idle": IDLE_POLY},
            confidence_thresholds={"default": 0.40, "idle": 0.25},
            outside_state="away",
        )

    def test_point_in_polygon(self) -> None:
        self.assertTrue(point_in_polygon((0.25, 0.50), ACTIVE_POLY))
        self.assertFalse(point_in_polygon((0.75, 0.50), ACTIVE_POLY))
        self.assertTrue(point_in_polygon((0.75, 0.50), IDLE_POLY))

    def test_classify_active_and_idle(self) -> None:
        active_det = Detection(0.15, 0.25, 0.35, 0.80, confidence=0.80)
        idle_det = Detection(0.60, 0.40, 0.85, 0.75, confidence=0.30)  # allowed by lower idle threshold

        state_active, det = classify_frame([active_det], self.config)
        self.assertEqual(state_active, "active")
        self.assertEqual(det, active_det)

        state_idle, det = classify_frame([idle_det], self.config)
        self.assertEqual(state_idle, "idle")
        self.assertEqual(det, idle_det)

    def test_low_conf_rejected_for_active_only(self) -> None:
        weak_active = Detection(0.15, 0.25, 0.35, 0.80, confidence=0.30)
        state, det = classify_frame([weak_active], self.config)
        self.assertEqual(state, "away")
        self.assertIsNone(det)

    def test_outside_state_room_other(self) -> None:
        self.config.outside_state = "room_other"
        hallway_det = Detection(0.46, 0.10, 0.54, 0.90, confidence=0.85)
        state, det = classify_frame([hallway_det], self.config)
        self.assertEqual(state, "room_other")
        self.assertEqual(det, hallway_det)

    def test_save_and_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "zones.json"
            self.config.save(path)
            loaded = ZoneConfig.load(path)
            self.assertEqual(loaded.camera_index, 0)
            self.assertEqual(loaded.outside_state, "away")
            self.assertAlmostEqual(loaded.threshold_for("idle"), 0.25)
            self.assertEqual(len(loaded.zones["active"]), 4)


class StateDebouncerTests(unittest.TestCase):
    def test_debounces_transient_blip(self) -> None:
        d = StateDebouncer(confirm_count=3)
        t0 = datetime(2026, 12, 25, 17, 0, 0, tzinfo=timezone.utc)

        tr0 = d.update("active", t0)
        self.assertIsNotNone(tr0)
        self.assertEqual(tr0.new_state, "active")

        # Single walk-past reading does not switch state.
        self.assertIsNone(d.update("idle", t0 + timedelta(seconds=3)))
        self.assertIsNone(d.update("active", t0 + timedelta(seconds=6)))
        self.assertEqual(d.current_state, "active")

        # Three consecutive idle readings switch state.
        self.assertIsNone(d.update("idle", t0 + timedelta(seconds=9)))
        self.assertIsNone(d.update("idle", t0 + timedelta(seconds=12)))
        tr = d.update("idle", t0 + timedelta(seconds=15))
        self.assertIsNotNone(tr)
        self.assertEqual(tr.previous_state, "active")
        self.assertEqual(tr.new_state, "idle")


class DatabaseTests(unittest.TestCase):
    def test_sessions_and_daily_totals(self) -> None:
        t0 = datetime(2026, 12, 25, 10, 0, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            with AccountabilityDB(db_path) as db:
                db.start_session("active", t0)
                db.start_session("idle", t0 + timedelta(minutes=30))
                db.close_open_sessions(t0 + timedelta(minutes=45))
                db.log_observation(
                    ts=t0 + timedelta(minutes=5),
                    raw_state="active",
                    confirmed_state="active",
                    confidence=0.91,
                    anchor=(0.25, 0.45),
                )
                local_day = t0.astimezone().date()
                totals = db.get_daily_totals(local_day)
                self.assertAlmostEqual(totals["active"], 1800.0)
                self.assertAlmostEqual(totals["idle"], 900.0)

    def test_relabel_delete_and_trends(self) -> None:
        local_tz = datetime.now().astimezone().tzinfo
        day = datetime(2026, 12, 25, 12, 0, 0, tzinfo=local_tz)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            with AccountabilityDB(db_path) as db:
                sid1 = db.start_session("active", day)
                sid2 = db.start_session("away", day + timedelta(minutes=20))
                db.close_open_sessions(day + timedelta(minutes=30))

                self.assertTrue(db.update_session_state(sid2, "idle"))
                sessions = db.get_sessions_for_day(day.date())
                self.assertEqual(sessions[1]["state"], "idle")
                self.assertEqual(sessions[1]["source"], "manual")

                trends = db.get_range_totals(days=3, end_day=day.date())
                self.assertEqual(len(trends), 3)
                self.assertAlmostEqual(trends[-1]["totals"]["active"], 1200.0)
                self.assertAlmostEqual(trends[-1]["totals"]["idle"], 600.0)

                self.assertTrue(db.delete_session(sid1))
                self.assertFalse(db.delete_session(sid1))
                self.assertEqual(len(db.get_sessions_for_day(day.date())), 1)

    def test_midnight_clipping(self) -> None:
        local_tz = datetime.now().astimezone().tzinfo
        late = datetime(2026, 12, 25, 23, 30, 0, tzinfo=local_tz)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            with AccountabilityDB(db_path) as db:
                db.start_session("idle", late)
                db.close_open_sessions(late + timedelta(hours=1))
                d1 = db.get_daily_totals(late.date())
                d2 = db.get_daily_totals((late + timedelta(days=1)).date())
                self.assertAlmostEqual(d1["idle"], 1800.0)
                self.assertAlmostEqual(d2["idle"], 1800.0)


class OccupancyTests(unittest.TestCase):
    def test_polygon_bbox_padded_and_clamped(self) -> None:
        x1, y1, x2, y2 = polygon_bbox(IDLE_POLY, pad=0.10)
        self.assertAlmostEqual(x1, 0.45)
        self.assertAlmostEqual(y1, 0.15)
        self.assertAlmostEqual(x2, 1.0)
        self.assertAlmostEqual(y2, 1.0)

    def test_zones_overlap_warning(self) -> None:
        overlapping = {
            "active": [(0.2, 0.2), (0.7, 0.2), (0.7, 0.9), (0.2, 0.9)],
            "idle": [(0.0, 0.2), (0.4, 0.2), (0.4, 0.9), (0.0, 0.9)],
        }
        warnings = zones_overlap_warning(overlapping)
        self.assertEqual(len(warnings), 1)
        self.assertGreater(warnings[0][2], 0.4)

    def test_merge_detections_dedupes_iou(self) -> None:
        a = Detection(0.10, 0.20, 0.30, 0.60, confidence=0.45)
        b = Detection(0.11, 0.21, 0.31, 0.61, confidence=0.72)
        c = Detection(0.60, 0.20, 0.80, 0.60, confidence=0.80)
        merged = merge_detections([a], [b, c])
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0], c)
        self.assertEqual(merged[1], b)

    def test_occupancy_ref_detects_change(self) -> None:
        rng = np.random.default_rng(0)
        empty = np.full((180, 320, 3), 120, dtype=np.uint8)
        empty += rng.integers(0, 12, size=empty.shape, dtype=np.uint8)
        ref = ZoneOccupancyRef(empty, IDLE_POLY)
        self.assertLess(ref.change_score(empty), 0.02)

        occupied = empty.copy()
        occupied[60:150, 190:290] = 35
        self.assertGreater(ref.change_score(occupied), 0.25)


if __name__ == "__main__":
    unittest.main()

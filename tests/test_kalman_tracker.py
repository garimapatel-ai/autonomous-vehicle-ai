"""Tests for the Kalman multi-object tracker."""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.prediction.kalman_tracker import KalmanFilter, MultiObjectTracker, iou_2d


class TestKalmanFilter:

    def setup_method(self):
        self.kf = KalmanFilter(dt=0.1)

    def test_predict_returns_correct_shape(self):
        state = np.zeros(6)
        P = np.eye(6)
        s_pred, P_pred = self.kf.predict(state, P)
        assert s_pred.shape == (6,)
        assert P_pred.shape == (6, 6)

    def test_predict_increases_uncertainty(self):
        state = np.zeros(6)
        P = np.eye(6)
        _, P_pred = self.kf.predict(state, P)
        assert np.trace(P_pred) > np.trace(P)

    def test_update_reduces_uncertainty(self):
        state = np.zeros(6)
        P = np.eye(6) * 100
        meas = np.array([1.0, 2.0])
        _, P_upd = self.kf.update(state, P, meas)
        assert np.trace(P_upd) < np.trace(P)

    def test_predict_then_update_converges(self):
        state = np.zeros(6)
        P = np.eye(6) * 100
        true_pos = np.array([5.0, 3.0])
        for _ in range(20):
            state, P = self.kf.predict(state, P)
            meas = true_pos + np.random.randn(2) * 0.1
            state, P = self.kf.update(state, P, meas)
        assert abs(state[0] - true_pos[0]) < 1.0
        assert abs(state[1] - true_pos[1]) < 1.0


class TestIoU:

    def test_identical_boxes(self):
        box = [0, 0, 10, 10]
        assert iou_2d(box, box) == pytest.approx(1.0)

    def test_non_overlapping_boxes(self):
        assert iou_2d([0, 0, 5, 5], [10, 10, 15, 15]) == 0.0

    def test_partial_overlap(self):
        iou = iou_2d([0, 0, 10, 10], [5, 5, 15, 15])
        assert 0 < iou < 1


class TestMultiObjectTracker:

    def setup_method(self):
        self.tracker = MultiObjectTracker(max_misses=3, min_hits=2)

    def _make_det(self, cx, cy, cls='car'):
        return {'bbox': [cx-20, cy-20, cx+20, cy+20], 'class_name': cls, 'confidence': 0.9}

    def test_new_detections_spawn_tracks(self):
        dets = [self._make_det(100, 100), self._make_det(300, 200)]
        self.tracker.update(dets)
        assert len(self.tracker.tracks) == 2

    def test_confirmed_after_min_hits(self):
        det = [self._make_det(100, 100)]
        self.tracker.update(det)
        self.tracker.update(det)
        confirmed = [t for t in self.tracker.tracks if t.is_confirmed]
        assert len(confirmed) >= 1

    def test_tracks_deleted_after_max_misses(self):
        det = [self._make_det(100, 100)]
        for _ in range(3):
            self.tracker.update(det)
        # No detections for max_misses+1 frames
        for _ in range(5):
            self.tracker.update([])
        assert len(self.tracker.tracks) == 0

    def test_stats_returns_dict(self):
        self.tracker.update([self._make_det(50, 50)])
        stats = self.tracker.get_stats()
        assert 'total_tracks' in stats
        assert 'frames_processed' in stats

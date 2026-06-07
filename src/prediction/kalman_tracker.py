"""
Multi-Object Kalman Tracker — constant-velocity model for robust object tracking across frames.
Handles association, track lifecycle (init / update / delete), and occlusion recovery.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from scipy.optimize import linear_sum_assignment
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Track:
    """Single tracked object with Kalman state."""
    track_id: int
    class_name: str
    # State: [x, y, vx, vy, ax, ay]
    state: np.ndarray
    # 6x6 covariance
    P: np.ndarray
    hits: int = 1
    misses: int = 0
    age: int = 0
    is_confirmed: bool = False
    history: List[np.ndarray] = field(default_factory=list)

    @property
    def position(self) -> np.ndarray:
        return self.state[:2]

    @property
    def velocity(self) -> np.ndarray:
        return self.state[2:4]

    @property
    def bbox_estimate(self) -> List[float]:
        """Estimate bounding box center from state."""
        return [float(self.state[0]), float(self.state[1])]


class KalmanFilter:
    """
    Constant-acceleration Kalman filter.
    State: [x, y, vx, vy, ax, ay]
    Observation: [x, y]
    """

    def __init__(self, dt: float = 0.1):
        self.dt = dt
        n, m = 6, 2  # state dim, measurement dim

        # State transition: position → velocity → acceleration
        self.F = np.eye(n)
        self.F[0, 2] = dt; self.F[1, 3] = dt
        self.F[0, 4] = 0.5 * dt**2; self.F[1, 5] = 0.5 * dt**2
        self.F[2, 4] = dt; self.F[3, 5] = dt

        # Observation: only x, y
        self.H = np.zeros((m, n))
        self.H[0, 0] = 1.0; self.H[1, 1] = 1.0

        # Process noise
        q = 0.5
        self.Q = np.eye(n) * q
        self.Q[4:, 4:] *= 3.0   # higher uncertainty on acceleration

        # Measurement noise
        self.R = np.eye(m) * 0.5

    def predict(self, state: np.ndarray, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        state_pred = self.F @ state
        P_pred = self.F @ P @ self.F.T + self.Q
        return state_pred, P_pred

    def update(self, state: np.ndarray, P: np.ndarray,
               measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        S = self.H @ P @ self.H.T + self.R
        K = P @ self.H.T @ np.linalg.inv(S)
        innovation = measurement - self.H @ state
        state_upd = state + K @ innovation
        P_upd = (np.eye(len(state)) - K @ self.H) @ P
        return state_upd, P_upd


def iou_2d(boxA: List[float], boxB: List[float]) -> float:
    """Compute 2D IoU between two [x1,y1,x2,y2] boxes."""
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    aA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    aB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / (aA + aB - inter)


class MultiObjectTracker:
    """
    SORT-style multi-object tracker using Kalman filters + Hungarian assignment.
    Manages a pool of tracks and associates new detections each frame.
    """

    def __init__(self, max_misses: int = 3, min_hits: int = 2,
                 iou_threshold: float = 0.3, dt: float = 0.1):
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.kf = KalmanFilter(dt)
        self._next_id = 0
        self.tracks: List[Track] = []
        self.frame_count = 0

    def _init_track(self, detection: Dict) -> Track:
        """Create a new track from a detection."""
        cx = (detection['bbox'][0] + detection['bbox'][2]) / 2
        cy = (detection['bbox'][1] + detection['bbox'][3]) / 2
        state = np.array([cx, cy, 0, 0, 0, 0], dtype=float)
        P = np.eye(6) * 100.0
        track = Track(
            track_id=self._next_id,
            class_name=detection.get('class_name', 'unknown'),
            state=state, P=P
        )
        self._next_id += 1
        return track

    def _predict_all(self):
        for t in self.tracks:
            t.state, t.P = self.kf.predict(t.state, t.P)
            t.age += 1

    def _associate(self, detections: List[Dict]) -> Tuple[List, List, List]:
        """Hungarian algorithm association based on IoU."""
        if not self.tracks or not detections:
            return [], list(range(len(detections))), list(range(len(self.tracks)))

        iou_matrix = np.zeros((len(self.tracks), len(detections)))
        for ti, track in enumerate(self.tracks):
            px, py = track.state[0], track.state[1]
            pred_box = [px - 50, py - 50, px + 50, py + 50]
            for di, det in enumerate(detections):
                iou_matrix[ti, di] = iou_2d(pred_box, det['bbox'])

        ti_matched, di_matched = linear_sum_assignment(-iou_matrix)

        matched, unmatched_dets, unmatched_trks = [], [], []
        matched_di = set()

        for ti, di in zip(ti_matched, di_matched):
            if iou_matrix[ti, di] >= self.iou_threshold:
                matched.append((ti, di))
                matched_di.add(di)
            else:
                unmatched_trks.append(ti)

        unmatched_dets = [i for i in range(len(detections)) if i not in matched_di]
        matched_ti = {m[0] for m in matched}
        unmatched_trks += [i for i in range(len(self.tracks)) if i not in matched_ti]

        return matched, unmatched_dets, list(set(unmatched_trks))

    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Update tracker with new detections.
        Returns list of active confirmed tracks.
        """
        self.frame_count += 1
        self._predict_all()

        matched, unmatched_dets, unmatched_trks = self._associate(detections)

        # Update matched tracks
        for ti, di in matched:
            det = detections[di]
            cx = (det['bbox'][0] + det['bbox'][2]) / 2
            cy = (det['bbox'][1] + det['bbox'][3]) / 2
            meas = np.array([cx, cy])
            self.tracks[ti].state, self.tracks[ti].P = self.kf.update(
                self.tracks[ti].state, self.tracks[ti].P, meas
            )
            self.tracks[ti].hits += 1
            self.tracks[ti].misses = 0
            self.tracks[ti].history.append(self.tracks[ti].state[:2].copy())
            if self.tracks[ti].hits >= self.min_hits:
                self.tracks[ti].is_confirmed = True

        # Mark missed tracks
        for ti in unmatched_trks:
            self.tracks[ti].misses += 1

        # Spawn new tracks for unmatched detections
        for di in unmatched_dets:
            self.tracks.append(self._init_track(detections[di]))

        # Remove dead tracks
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]

        active = []
        for t in self.tracks:
            if t.is_confirmed:
                active.append({
                    'track_id': t.track_id,
                    'class_name': t.class_name,
                    'position': t.position.tolist(),
                    'velocity': t.velocity.tolist(),
                    'age': t.age,
                    'hits': t.hits,
                })
        return active

    def get_stats(self) -> Dict:
        return {
            'total_tracks': self._next_id,
            'active_tracks': len(self.tracks),
            'confirmed_tracks': sum(1 for t in self.tracks if t.is_confirmed),
            'frames_processed': self.frame_count,
        }


if __name__ == '__main__':
    tracker = MultiObjectTracker(max_misses=3, min_hits=2)

    np.random.seed(42)
    for frame in range(30):
        n_dets = np.random.randint(2, 8)
        dets = []
        for _ in range(n_dets):
            cx, cy = np.random.uniform(100, 1800), np.random.uniform(200, 900)
            w, h = np.random.uniform(40, 200), np.random.uniform(40, 200)
            dets.append({
                'bbox': [cx-w/2, cy-h/2, cx+w/2, cy+h/2],
                'class_name': np.random.choice(['car', 'pedestrian', 'cyclist']),
                'confidence': np.random.uniform(0.6, 0.99)
            })

        active = tracker.update(dets)
        if frame % 5 == 0:
            logger.info(f"Frame {frame:3d} | Detections: {n_dets} | Active tracks: {len(active)}")

    stats = tracker.get_stats()
    print(f"\nTracker stats: {stats}")

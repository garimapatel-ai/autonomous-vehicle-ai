"""
Synthetic Autonomous Driving Data Generator
Generates realistic camera frames, LiDAR point clouds, and sensor data for training.
"""

import numpy as np
import pandas as pd
import json
import os
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from typing import List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

np.random.seed(42)


@dataclass
class BoundingBox:
    """3D bounding box for detected objects."""
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    class_id: int
    class_name: str
    confidence: float
    depth: float  # distance in meters
    velocity: Tuple[float, float] = (0.0, 0.0)


@dataclass
class LiDARPoint:
    """Single LiDAR point with intensity and ring info."""
    x: float
    y: float
    z: float
    intensity: float
    ring: int


@dataclass
class DrivingFrame:
    """Complete driving frame with all sensor data."""
    frame_id: int
    timestamp: str
    ego_position: Tuple[float, float, float]  # x, y, heading
    ego_velocity: float  # m/s
    ego_steering: float  # degrees
    objects: List[dict]
    lidar_points_count: int
    weather: str
    road_type: str
    traffic_density: str
    lane_markings: List[dict]
    traffic_signals: List[dict]
    label: str  # go_straight, turn_left, turn_right, stop, slow_down, lane_change


class DrivingDataGenerator:
    """Generates realistic multi-modal autonomous driving data."""

    OBJECT_CLASSES = {
        0: 'car', 1: 'truck', 2: 'pedestrian', 3: 'cyclist',
        4: 'motorcycle', 5: 'bus', 6: 'traffic_sign', 7: 'traffic_light'
    }
    WEATHER = ['clear', 'cloudy', 'rain', 'fog', 'night']
    ROAD_TYPES = ['highway', 'urban', 'suburban', 'intersection', 'parking_lot']
    TRAFFIC_DENSITY = ['empty', 'light', 'moderate', 'heavy', 'congested']
    ACTIONS = ['go_straight', 'turn_left', 'turn_right', 'stop', 'slow_down',
               'lane_change_left', 'lane_change_right', 'emergency_brake']

    def __init__(self, n_frames: int = 50000):
        self.n_frames = n_frames

    def _generate_objects(self, road_type: str, density: str) -> List[dict]:
        """Generate realistic object detections for a frame."""
        density_map = {'empty': (0, 2), 'light': (1, 5), 'moderate': (3, 10),
                       'heavy': (8, 20), 'congested': (15, 30)}
        n_min, n_max = density_map[density]
        n_objects = np.random.randint(n_min, n_max + 1)

        objects = []
        for _ in range(n_objects):
            class_id = np.random.choice(list(self.OBJECT_CLASSES.keys()),
                                         p=[0.35, 0.1, 0.2, 0.08, 0.05, 0.05, 0.1, 0.07])
            depth = np.random.uniform(3, 100)
            size_factor = max(0.1, 1.0 - depth / 120)

            w = np.random.uniform(30, 200) * size_factor
            h = np.random.uniform(30, 250) * size_factor
            cx = np.random.uniform(100, 1820)
            cy = np.random.uniform(200, 900)

            objects.append({
                'class_id': int(class_id),
                'class_name': self.OBJECT_CLASSES[class_id],
                'bbox': [round(cx - w/2, 1), round(cy - h/2, 1),
                         round(cx + w/2, 1), round(cy + h/2, 1)],
                'confidence': round(np.random.uniform(0.6, 0.99), 3),
                'depth_m': round(depth, 2),
                'velocity_ms': [round(np.random.uniform(-15, 15), 2),
                                round(np.random.uniform(-2, 2), 2)],
                'is_occluded': bool(np.random.random() < 0.15),
                'truncated': bool(np.random.random() < 0.1),
            })

        return objects

    def _generate_lidar_points(self, n_objects: int) -> int:
        """Simulate LiDAR point cloud size."""
        base_points = np.random.randint(80000, 150000)
        object_points = n_objects * np.random.randint(200, 2000)
        return base_points + object_points

    def _generate_lane_markings(self, road_type: str) -> List[dict]:
        """Generate lane marking detections."""
        n_lanes = {'highway': 4, 'urban': 3, 'suburban': 2,
                   'intersection': 3, 'parking_lot': 1}
        markings = []
        for i in range(n_lanes.get(road_type, 2)):
            markings.append({
                'lane_id': i,
                'type': np.random.choice(['solid', 'dashed', 'double_solid']),
                'color': np.random.choice(['white', 'yellow']),
                'confidence': round(np.random.uniform(0.8, 0.99), 3),
                'curvature': round(np.random.uniform(-0.01, 0.01), 5),
                'offset_m': round(i * 3.7 - 5.5, 2),
            })
        return markings

    def _generate_traffic_signals(self, road_type: str) -> List[dict]:
        """Generate traffic signal detections."""
        if road_type not in ['urban', 'intersection', 'suburban']:
            return []
        n_signals = np.random.randint(0, 4)
        signals = []
        for i in range(n_signals):
            signals.append({
                'signal_id': i,
                'state': np.random.choice(['green', 'yellow', 'red'], p=[0.5, 0.1, 0.4]),
                'distance_m': round(np.random.uniform(10, 80), 2),
                'confidence': round(np.random.uniform(0.85, 0.99), 3),
            })
        return signals

    def _determine_action(self, objects: List[dict], signals: List[dict],
                           road_type: str) -> str:
        """Determine ground truth driving action based on scene."""
        close_objects = [o for o in objects if o['depth_m'] < 15]
        red_signals = [s for s in signals if s['state'] == 'red' and s['distance_m'] < 40]

        if red_signals:
            return 'stop'
        if len(close_objects) > 5:
            return 'slow_down'
        if any(o['class_name'] == 'pedestrian' and o['depth_m'] < 10 for o in objects):
            return 'emergency_brake'
        if road_type == 'intersection':
            return np.random.choice(['turn_left', 'turn_right', 'go_straight'], p=[0.25, 0.25, 0.5])
        if road_type == 'highway' and np.random.random() < 0.1:
            return np.random.choice(['lane_change_left', 'lane_change_right'])
        return 'go_straight'

    def generate(self, output_dir: str = 'data') -> pd.DataFrame:
        """Generate full synthetic driving dataset."""
        os.makedirs(f'{output_dir}/raw', exist_ok=True)
        os.makedirs(f'{output_dir}/processed', exist_ok=True)

        logger.info(f"Generating {self.n_frames:,} driving frames...")
        frames = []

        base_time = datetime(2024, 6, 1, 8, 0, 0)
        x, y, heading = 0.0, 0.0, 0.0

        for i in range(self.n_frames):
            # Ego vehicle state
            velocity = np.clip(np.random.normal(15, 8), 0, 35)
            steering = np.clip(np.random.normal(0, 5), -45, 45)
            heading += steering * 0.01
            x += velocity * np.cos(heading) * 0.1
            y += velocity * np.sin(heading) * 0.1

            road_type = np.random.choice(self.ROAD_TYPES, p=[0.3, 0.3, 0.15, 0.15, 0.1])
            density = np.random.choice(self.TRAFFIC_DENSITY, p=[0.1, 0.25, 0.35, 0.2, 0.1])
            weather = np.random.choice(self.WEATHER, p=[0.4, 0.25, 0.15, 0.1, 0.1])

            objects = self._generate_objects(road_type, density)
            lane_markings = self._generate_lane_markings(road_type)
            traffic_signals = self._generate_traffic_signals(road_type)
            action = self._determine_action(objects, traffic_signals, road_type)

            frame = {
                'frame_id': i,
                'timestamp': (base_time + timedelta(milliseconds=i * 100)).isoformat(),
                'ego_x': round(x, 3),
                'ego_y': round(y, 3),
                'ego_heading': round(heading, 4),
                'ego_velocity_ms': round(velocity, 2),
                'ego_steering_deg': round(steering, 2),
                'n_objects': len(objects),
                'n_pedestrians': sum(1 for o in objects if o['class_name'] == 'pedestrian'),
                'n_vehicles': sum(1 for o in objects if o['class_name'] in ['car', 'truck', 'bus']),
                'closest_object_m': round(min((o['depth_m'] for o in objects), default=100), 2),
                'lidar_points': self._generate_lidar_points(len(objects)),
                'weather': weather,
                'road_type': road_type,
                'traffic_density': density,
                'n_lanes': len(lane_markings),
                'traffic_signal_state': traffic_signals[0]['state'] if traffic_signals else 'none',
                'action_label': action,
            }
            frames.append(frame)

            if (i + 1) % 10000 == 0:
                logger.info(f"  Generated {i+1:,}/{self.n_frames:,} frames")

        df = pd.DataFrame(frames)
        df.to_csv(f'{output_dir}/processed/driving_frames.csv', index=False)

        # Save detailed frame data
        with open(f'{output_dir}/raw/sample_frames.json', 'w') as f:
            json.dump(frames[:100], f, indent=2)

        # Stats
        logger.info(f"\n{'='*60}")
        logger.info(f"DATASET GENERATION COMPLETE")
        logger.info(f"{'='*60}")
        logger.info(f"  Total frames: {len(df):,}")
        logger.info(f"  Action distribution:")
        for action, count in df['action_label'].value_counts().items():
            logger.info(f"    {action}: {count:,} ({count/len(df):.1%})")
        logger.info(f"  Avg objects/frame: {df['n_objects'].mean():.1f}")
        logger.info(f"  Weather distribution: {dict(df['weather'].value_counts())}")

        return df


if __name__ == '__main__':
    gen = DrivingDataGenerator(n_frames=50000)
    df = gen.generate()
    print(f"\nDataset shape: {df.shape}")
    print(df.head())

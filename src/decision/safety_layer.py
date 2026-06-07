"""
Safety Layer — Hard-constraint collision avoidance and emergency intervention.
Sits between the RL agent and vehicle actuation, overriding unsafe commands.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SafetyEvent(Enum):
    CLEAR = "clear"
    SLOW_DOWN = "slow_down"
    EMERGENCY_BRAKE = "emergency_brake"
    OBSTACLE_AVOIDANCE = "obstacle_avoidance"
    SPEED_LIMIT = "speed_limit"
    LANE_DEPARTURE = "lane_departure"


@dataclass
class VehicleState:
    x: float
    y: float
    heading: float      # radians
    velocity: float     # m/s
    steering: float     # degrees
    acceleration: float # m/s²


@dataclass
class SafetyDecision:
    event: SafetyEvent
    original_action: str
    safe_action: str
    throttle: float     # [0, 1]
    brake: float        # [0, 1]
    steering_correction: float  # degrees
    ttc: float          # time-to-collision (s), inf if no threat
    reason: str


class CollisionPredictor:
    """Estimates time-to-collision (TTC) for surrounding objects."""

    def compute_ttc(self, ego: VehicleState, obj: Dict) -> float:
        """
        Compute TTC assuming constant velocity for both ego and object.
        Returns float('inf') if no collision predicted.
        """
        rel_x = obj['position'][0] - ego.x
        rel_y = obj['position'][1] - ego.y
        distance = np.sqrt(rel_x**2 + rel_y**2)

        obj_vx = obj.get('velocity', [0, 0])[0]
        obj_vy = obj.get('velocity', [0, 0])[1]
        ego_vx = ego.velocity * np.cos(ego.heading)
        ego_vy = ego.velocity * np.sin(ego.heading)

        rel_vx = ego_vx - obj_vx
        rel_vy = ego_vy - obj_vy
        closing_speed = (rel_x * rel_vx + rel_y * rel_vy) / (distance + 1e-6)

        if closing_speed <= 0:
            return float('inf')

        ttc = distance / closing_speed
        return max(0.0, ttc)

    def find_critical_objects(self, ego: VehicleState,
                               objects: List[Dict],
                               ttc_threshold: float = 4.0) -> List[Tuple[Dict, float]]:
        critical = []
        for obj in objects:
            ttc = self.compute_ttc(ego, obj)
            if ttc < ttc_threshold:
                critical.append((obj, ttc))
        return sorted(critical, key=lambda x: x[1])


class LaneDepartureDetector:
    """Detects if the vehicle is drifting out of lane."""

    def __init__(self, max_lateral_offset: float = 1.5):
        self.max_lateral_offset = max_lateral_offset

    def check(self, ego: VehicleState, lane_markings: List[Dict]) -> Tuple[bool, float]:
        """
        Returns (is_departing, lateral_offset).
        Uses first available lane marking to estimate offset.
        """
        if not lane_markings:
            return False, 0.0

        offsets = [lm.get('offset_m', 0.0) for lm in lane_markings]
        center_offset = np.mean(offsets) if offsets else 0.0
        lateral_offset = abs(center_offset)
        return lateral_offset > self.max_lateral_offset, float(center_offset)


class SpeedController:
    """Enforces speed limits and computes safe speed for current scene."""

    def __init__(self, max_speed: float = 30.0):
        self.max_speed = max_speed
        self.speed_limits = {
            'highway': 33.3,   # 120 km/h
            'urban': 13.9,     # 50 km/h
            'suburban': 16.7,  # 60 km/h
            'intersection': 8.3,  # 30 km/h
            'parking_lot': 2.8,   # 10 km/h
        }

    def safe_speed(self, ego: VehicleState, road_type: str,
                   min_ttc: float) -> float:
        limit = self.speed_limits.get(road_type, self.max_speed)
        # Reduce speed proportionally as TTC shrinks below 6s
        ttc_factor = min(1.0, max(0.0, (min_ttc - 2.0) / 4.0))
        return min(limit, ego.velocity * ttc_factor + 2.0)


class SafetyLayer:
    """
    Hard safety filter applied to every action before vehicle execution.
    Cannot be overridden by the RL agent.
    """

    def __init__(self,
                 emergency_ttc: float = 2.0,
                 caution_ttc: float = 4.0,
                 max_speed: float = 30.0):
        self.emergency_ttc = emergency_ttc
        self.caution_ttc = caution_ttc
        self.collision_predictor = CollisionPredictor()
        self.lane_detector = LaneDepartureDetector()
        self.speed_controller = SpeedController(max_speed)
        self.intervention_count = 0
        self.total_decisions = 0

    def check(self, ego: VehicleState, proposed_action: str,
              objects: List[Dict], lane_markings: List[Dict],
              road_type: str = 'urban') -> SafetyDecision:
        """
        Evaluate proposed action and return safe (possibly overridden) decision.
        """
        self.total_decisions += 1

        critical = self.collision_predictor.find_critical_objects(
            ego, objects, self.caution_ttc
        )
        min_ttc = critical[0][1] if critical else float('inf')
        is_departing, lateral_offset = self.lane_detector.check(ego, lane_markings)
        safe_speed = self.speed_controller.safe_speed(ego, road_type, min_ttc)

        # ── Emergency brake ──────────────────────────────────────────
        if min_ttc <= self.emergency_ttc:
            self.intervention_count += 1
            obj_name = critical[0][0].get('class_name', 'object')
            return SafetyDecision(
                event=SafetyEvent.EMERGENCY_BRAKE,
                original_action=proposed_action,
                safe_action='emergency_brake',
                throttle=0.0, brake=1.0, steering_correction=0.0,
                ttc=min_ttc,
                reason=f"TTC={min_ttc:.2f}s with {obj_name} — emergency brake engaged"
            )

        # ── Caution: slow down ────────────────────────────────────────
        if min_ttc <= self.caution_ttc or ego.velocity > safe_speed * 1.1:
            self.intervention_count += 1
            throttle = max(0.0, (safe_speed - ego.velocity) / safe_speed)
            brake = max(0.0, (ego.velocity - safe_speed) / ego.velocity) if ego.velocity > 0 else 0.0
            return SafetyDecision(
                event=SafetyEvent.SLOW_DOWN,
                original_action=proposed_action,
                safe_action='slow_down',
                throttle=throttle, brake=brake, steering_correction=0.0,
                ttc=min_ttc,
                reason=f"TTC={min_ttc:.2f}s — reducing speed to {safe_speed:.1f} m/s"
            )

        # ── Lane departure correction ─────────────────────────────────
        if is_departing:
            self.intervention_count += 1
            correction = np.clip(-lateral_offset * 5.0, -15.0, 15.0)
            return SafetyDecision(
                event=SafetyEvent.LANE_DEPARTURE,
                original_action=proposed_action,
                safe_action='steer_correction',
                throttle=0.5, brake=0.0, steering_correction=float(correction),
                ttc=min_ttc,
                reason=f"Lane departure detected (offset={lateral_offset:.2f}m)"
            )

        # ── All clear — pass through ──────────────────────────────────
        return SafetyDecision(
            event=SafetyEvent.CLEAR,
            original_action=proposed_action,
            safe_action=proposed_action,
            throttle=0.7, brake=0.0, steering_correction=0.0,
            ttc=min_ttc,
            reason="No safety hazard detected"
        )

    @property
    def intervention_rate(self) -> float:
        if self.total_decisions == 0:
            return 0.0
        return self.intervention_count / self.total_decisions

    def summary(self) -> Dict:
        return {
            'total_decisions': self.total_decisions,
            'interventions': self.intervention_count,
            'intervention_rate': f"{self.intervention_rate:.2%}",
        }


if __name__ == '__main__':
    safety = SafetyLayer(emergency_ttc=2.0, caution_ttc=4.0)

    ego = VehicleState(x=0, y=0, heading=0, velocity=15.0, steering=0, acceleration=0)

    scenarios = [
        # Normal driving
        {'objects': [{'position': [50, 0], 'velocity': [10, 0], 'class_name': 'car'}],
         'action': 'go_straight', 'label': 'Normal'},
        # Caution zone
        {'objects': [{'position': [20, 0], 'velocity': [5, 0], 'class_name': 'car'}],
         'action': 'go_straight', 'label': 'Caution'},
        # Emergency
        {'objects': [{'position': [5, 0], 'velocity': [0, 0], 'class_name': 'pedestrian'}],
         'action': 'go_straight', 'label': 'Emergency'},
    ]

    lane_markings = [{'offset_m': -1.85}, {'offset_m': 1.85}]

    for s in scenarios:
        decision = safety.check(ego, s['action'], s['objects'], lane_markings)
        print(f"\n[{s['label']}] TTC={decision.ttc:.2f}s")
        print(f"  Event:  {decision.event.value}")
        print(f"  Action: {decision.original_action} → {decision.safe_action}")
        print(f"  Reason: {decision.reason}")

    print(f"\nSafety summary: {safety.summary()}")

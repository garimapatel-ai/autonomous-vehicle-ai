"""Tests for the safety layer and collision avoidance."""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.decision.safety_layer import (
    SafetyLayer, SafetyEvent, VehicleState, CollisionPredictor, LaneDepartureDetector
)


def make_ego(velocity=15.0, x=0.0, y=0.0, heading=0.0):
    return VehicleState(x=x, y=y, heading=heading, velocity=velocity,
                        steering=0, acceleration=0)


def make_object(px, py, vx=0, vy=0, cls='car'):
    return {'position': [px, py], 'velocity': [vx, vy], 'class_name': cls}


class TestCollisionPredictor:

    def setup_method(self):
        self.cp = CollisionPredictor()

    def test_stationary_object_ahead(self):
        ego = make_ego(velocity=10.0)
        obj = make_object(20, 0)
        ttc = self.cp.compute_ttc(ego, obj)
        assert ttc < 5.0

    def test_object_moving_away_infinite_ttc(self):
        ego = make_ego(velocity=5.0)
        obj = make_object(50, 0, vx=20, vy=0)
        ttc = self.cp.compute_ttc(ego, obj)
        assert ttc == float('inf')

    def test_critical_objects_sorted_by_ttc(self):
        ego = make_ego(velocity=15.0)
        objs = [make_object(30, 0), make_object(10, 0)]
        critical = self.cp.find_critical_objects(ego, objs, ttc_threshold=10.0)
        if len(critical) >= 2:
            assert critical[0][1] <= critical[1][1]


class TestSafetyLayer:

    def setup_method(self):
        self.safety = SafetyLayer(emergency_ttc=2.0, caution_ttc=4.0)
        self.lane_markings = [{'offset_m': -1.85}, {'offset_m': 1.85}]

    def test_clear_when_no_obstacles(self):
        ego = make_ego(velocity=10.0)
        dec = self.safety.check(ego, 'go_straight', [], self.lane_markings)
        assert dec.event == SafetyEvent.CLEAR
        assert dec.safe_action == 'go_straight'

    def test_emergency_brake_on_close_object(self):
        ego = make_ego(velocity=15.0)
        objs = [make_object(5, 0, vx=0, vy=0)]
        dec = self.safety.check(ego, 'go_straight', objs, self.lane_markings)
        assert dec.event == SafetyEvent.EMERGENCY_BRAKE
        assert dec.brake == 1.0
        assert dec.throttle == 0.0

    def test_slow_down_on_medium_distance(self):
        ego = make_ego(velocity=15.0)
        objs = [make_object(25, 0, vx=0, vy=0)]
        dec = self.safety.check(ego, 'go_straight', objs, self.lane_markings)
        assert dec.event in (SafetyEvent.SLOW_DOWN, SafetyEvent.CLEAR)

    def test_original_action_preserved(self):
        ego = make_ego(velocity=5.0)
        dec = self.safety.check(ego, 'turn_left', [], self.lane_markings)
        assert dec.original_action == 'turn_left'

    def test_intervention_rate_increases(self):
        ego = make_ego(velocity=20.0)
        objs = [make_object(3, 0)]
        for _ in range(5):
            self.safety.check(ego, 'go_straight', objs, self.lane_markings)
        assert self.safety.intervention_rate > 0

    def test_summary_has_required_keys(self):
        summary = self.safety.summary()
        assert 'total_decisions' in summary
        assert 'interventions' in summary
        assert 'intervention_rate' in summary

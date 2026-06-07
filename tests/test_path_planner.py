"""Tests for the A* path planner and occupancy grid."""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.decision.path_planner import OccupancyGrid, AStarPlanner, CubicSplineInterpolator, PathPlanner


class TestOccupancyGrid:

    def setup_method(self):
        self.grid = OccupancyGrid(width=100, height=100, resolution=1.0, origin=(-50, -50))

    def test_world_to_grid_and_back(self):
        wx, wy = 10.0, -5.0
        gx, gy = self.grid.world_to_grid(wx, wy)
        bx, by = self.grid.grid_to_world(gx, gy)
        assert abs(bx - wx) < 1.0
        assert abs(by - wy) < 1.0

    def test_free_by_default(self):
        assert self.grid.is_free(50, 50)

    def test_obstacle_marks_grid(self):
        self.grid.add_obstacle(0, 0, radius=3.0)
        gx, gy = self.grid.world_to_grid(0, 0)
        assert not self.grid.is_free(gx, gy)

    def test_out_of_bounds_not_free(self):
        assert not self.grid.is_free(-1, 50)
        assert not self.grid.is_free(50, 200)


class TestAStarPlanner:

    def setup_method(self):
        self.grid = OccupancyGrid(width=200, height=200, resolution=0.5, origin=(-50, -50))
        self.planner = AStarPlanner(self.grid, inflation_radius=0.5)

    def test_finds_path_on_empty_grid(self):
        path = self.planner.plan((0, 0), (20, 0))
        assert path is not None
        assert len(path) >= 2

    def test_path_starts_near_start(self):
        path = self.planner.plan((0, 0), (20, 0))
        assert abs(path[0][0]) < 2.0
        assert abs(path[0][1]) < 2.0

    def test_path_ends_near_goal(self):
        path = self.planner.plan((0, 0), (20, 0))
        assert abs(path[-1][0] - 20) < 2.0


class TestCubicSplineInterpolator:

    def setup_method(self):
        self.spline = CubicSplineInterpolator()

    def test_returns_requested_number_of_points(self):
        path = [(0, 0), (5, 2), (10, 0), (15, -2), (20, 0)]
        waypoints = self.spline.smooth(path, n_points=50)
        assert len(waypoints) == 50

    def test_waypoints_have_heading(self):
        path = [(i, 0) for i in range(10)]
        waypoints = self.spline.smooth(path, n_points=20)
        assert all(hasattr(wp, 'heading') for wp in waypoints)

    def test_single_point_input(self):
        waypoints = self.spline.smooth([(5, 5)], n_points=10)
        assert len(waypoints) == 1


class TestPathPlanner:

    def setup_method(self):
        self.planner = PathPlanner(grid_resolution=0.5)

    def test_plan_returns_waypoints(self):
        result = self.planner.plan(start=(0, 0), goal=(30, 0))
        assert result is not None
        assert len(result) > 0

    def test_plan_with_obstacles(self):
        obstacles = [{'position': [15, 0], 'class_name': 'car'}]
        result = self.planner.plan((0, 0), (30, 0), obstacles=obstacles)
        # May return None if blocked — just ensure no crash
        assert result is None or len(result) > 0

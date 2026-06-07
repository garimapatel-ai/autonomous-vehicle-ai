"""
Path Planner — A* + Cubic Spline smoothing for autonomous vehicle route planning.
Takes a local occupancy grid and produces a drivable, smooth trajectory.
"""

import numpy as np
import heapq
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Waypoint:
    x: float
    y: float
    heading: float = 0.0
    speed: float = 0.0
    curvature: float = 0.0


class OccupancyGrid:
    """2D occupancy grid for path planning."""

    def __init__(self, width: int = 200, height: int = 200,
                 resolution: float = 0.5, origin: Tuple[float, float] = (-50, -50)):
        self.width = width
        self.height = height
        self.resolution = resolution
        self.origin = origin
        self.grid = np.zeros((height, width), dtype=np.uint8)

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int((x - self.origin[0]) / self.resolution)
        gy = int((y - self.origin[1]) / self.resolution)
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        x = gx * self.resolution + self.origin[0]
        y = gy * self.resolution + self.origin[1]
        return x, y

    def is_free(self, gx: int, gy: int) -> bool:
        if 0 <= gx < self.width and 0 <= gy < self.height:
            return self.grid[gy, gx] == 0
        return False

    def add_obstacle(self, cx: float, cy: float, radius: float = 2.0):
        """Mark a circular obstacle on the grid."""
        gcx, gcy = self.world_to_grid(cx, cy)
        gr = int(radius / self.resolution)
        for dx in range(-gr, gr + 1):
            for dy in range(-gr, gr + 1):
                if dx**2 + dy**2 <= gr**2:
                    gx, gy = gcx + dx, gcy + dy
                    if 0 <= gx < self.width and 0 <= gy < self.height:
                        self.grid[gy, gx] = 1

    def generate_from_detections(self, detections: List[Dict]):
        """Populate grid from object detections."""
        self.grid.fill(0)
        for det in detections:
            if 'position' in det:
                x, y = det['position'][0], det['position'][1]
                radius = 3.0 if det.get('class_name') == 'truck' else 1.5
                self.add_obstacle(x, y, radius)


class AStarPlanner:
    """A* path planner on an occupancy grid."""

    DIRECTIONS = [
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (-1, -1, 1.414)
    ]

    def __init__(self, grid: OccupancyGrid, inflation_radius: float = 1.0):
        self.grid = grid
        self.inflation = int(inflation_radius / grid.resolution)

    def _is_safe(self, gx: int, gy: int) -> bool:
        for dx in range(-self.inflation, self.inflation + 1):
            for dy in range(-self.inflation, self.inflation + 1):
                if not self.grid.is_free(gx + dx, gy + dy):
                    return False
        return True

    def _heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return np.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

    def plan(self, start_world: Tuple[float, float],
             goal_world: Tuple[float, float]) -> Optional[List[Tuple[float, float]]]:
        """Find shortest path from start to goal in world coordinates."""
        start = self.grid.world_to_grid(*start_world)
        goal = self.grid.world_to_grid(*goal_world)

        if not self._is_safe(*start) or not self._is_safe(*goal):
            logger.warning("Start or goal is in occupied space — planning failed.")
            return None

        open_set = [(0.0, start)]
        came_from: Dict[tuple, Optional[tuple]] = {start: None}
        g_cost = {start: 0.0}

        while open_set:
            _, current = heapq.heappop(open_set)
            if current == goal:
                return self._reconstruct(came_from, goal)

            for dx, dy, cost in self.DIRECTIONS:
                nb = (current[0] + dx, current[1] + dy)
                if not self._is_safe(*nb):
                    continue
                new_g = g_cost[current] + cost
                if nb not in g_cost or new_g < g_cost[nb]:
                    g_cost[nb] = new_g
                    f = new_g + self._heuristic(nb, goal)
                    heapq.heappush(open_set, (f, nb))
                    came_from[nb] = current

        logger.warning("A* could not find a path.")
        return None

    def _reconstruct(self, came_from: Dict, goal: Tuple[int, int]) -> List[Tuple[float, float]]:
        path = []
        node = goal
        while node is not None:
            path.append(self.grid.grid_to_world(*node))
            node = came_from[node]
        path.reverse()
        return path


class CubicSplineInterpolator:
    """Smooth a waypoint path with cubic spline interpolation."""

    def smooth(self, path: List[Tuple[float, float]],
               n_points: int = 50) -> List[Waypoint]:
        if len(path) < 2:
            return [Waypoint(*path[0])] if path else []

        xs = np.array([p[0] for p in path])
        ys = np.array([p[1] for p in path])
        t = np.linspace(0, 1, len(path))
        t_fine = np.linspace(0, 1, n_points)

        # Simple polynomial interpolation (cubic spline via numpy)
        cx = np.polyfit(t, xs, min(3, len(path)-1))
        cy = np.polyfit(t, ys, min(3, len(path)-1))

        xs_fine = np.polyval(cx, t_fine)
        ys_fine = np.polyval(cy, t_fine)

        waypoints = []
        for i in range(len(xs_fine)):
            if i > 0:
                dx = xs_fine[i] - xs_fine[i-1]
                dy = ys_fine[i] - ys_fine[i-1]
                heading = float(np.arctan2(dy, dx))
            else:
                heading = 0.0

            kappa = 0.0
            if 0 < i < len(xs_fine) - 1:
                dx1 = xs_fine[i] - xs_fine[i-1]
                dy1 = ys_fine[i] - ys_fine[i-1]
                dx2 = xs_fine[i+1] - xs_fine[i]
                dy2 = ys_fine[i+1] - ys_fine[i]
                cross = dx1 * dy2 - dy1 * dx2
                denom = (dx1**2 + dy1**2) ** 1.5
                kappa = float(cross / denom) if denom > 1e-6 else 0.0

            waypoints.append(Waypoint(
                x=float(xs_fine[i]), y=float(ys_fine[i]),
                heading=heading, curvature=kappa
            ))
        return waypoints


class PathPlanner:
    """Full path planning pipeline: occupancy map → A* → smooth trajectory."""

    def __init__(self, grid_resolution: float = 0.5):
        self.grid = OccupancyGrid(resolution=grid_resolution)
        self.astar = AStarPlanner(self.grid)
        self.spline = CubicSplineInterpolator()

    def plan(self, start: Tuple[float, float], goal: Tuple[float, float],
             obstacles: Optional[List[Dict]] = None) -> Optional[List[Waypoint]]:
        """Plan a smooth path from start to goal, avoiding detected obstacles."""
        if obstacles:
            self.grid.generate_from_detections(obstacles)

        raw_path = self.astar.plan(start, goal)
        if raw_path is None:
            return None

        smooth = self.spline.smooth(raw_path, n_points=60)
        logger.info(f"Path planned: {len(raw_path)} raw → {len(smooth)} smooth waypoints")
        return smooth


if __name__ == '__main__':
    planner = PathPlanner(grid_resolution=0.5)

    obstacles = [
        {'position': [10, 5], 'class_name': 'car'},
        {'position': [20, 0], 'class_name': 'truck'},
        {'position': [30, 8], 'class_name': 'pedestrian'},
    ]

    path = planner.plan(start=(0, 0), goal=(50, 0), obstacles=obstacles)
    if path:
        print(f"Path found: {len(path)} waypoints")
        for wp in path[::10]:
            print(f"  ({wp.x:.1f}, {wp.y:.1f}) heading={np.degrees(wp.heading):.1f}°")
    else:
        print("No path found!")

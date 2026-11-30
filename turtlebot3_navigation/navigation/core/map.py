#!/usr/bin/env python3
import numpy as np
import math
from scipy.ndimage import distance_transform_edt
from .pose2d import Pose2D
from nav_msgs.msg import OccupancyGrid


class Map:
    __DISTANCE_TRESHOLD        = 0.05
    __INFLATION_RADIUS    = 0.3
    __COST_SCALING_FACTOR = 30

    def __init__(
        self,
        cost_map: np.ndarray,
        resolution: float,
        origin: Pose2D,
    ):
        self.grid         = cost_map
        self.resolution   = resolution
        self.origin       = origin if origin else Pose2D(0, 0, 0)

    @staticmethod
    def from_occupancy_grid(
        occupancy_grid: np.ndarray,
        origin: Pose2D,
        resolution: float,
        poses: list = None,
    ) -> 'Map':
        occupancy_grid, origin = Map._expand_grid(
            occupancy_grid, origin, resolution, poses)
        distance_map = Map._distance_transform(occupancy_grid)
        cost_map     = Map._build_cost_map(distance_map, resolution)
        return Map(cost_map, resolution, origin)

    @staticmethod
    def _distance_transform(matrix: np.ndarray) -> np.ndarray:
        return distance_transform_edt(matrix == 0)

    @staticmethod
    def _build_cost_map(distance_map: np.ndarray, resolution: float) -> np.ndarray:
        d_meters = distance_map * resolution
        cost = np.zeros_like(d_meters, dtype=np.float64)

        inflated = d_meters <= Map.__INFLATION_RADIUS
        d_from_inscribed = np.maximum(0.0, d_meters[inflated] - Map.__DISTANCE_TRESHOLD)
        cost[inflated] = np.clip(
            99.0 * np.exp(-Map.__COST_SCALING_FACTOR * d_from_inscribed), 0.0, 99.0
        )

        cost[distance_map == 0] = 100.0

        return cost

    @staticmethod
    def _expand_grid(grid: np.ndarray, origin: Pose2D, resolution: float,
                     poses: list) -> tuple:
        if not poses:
            return grid, origin

        h, w = grid.shape
        cells = [(int((p.x - origin.x) / resolution), int((p.y - origin.y) / resolution))
                 for p in poses if p is not None]

        if not cells:
            return grid, origin

        xs = [c[0] for c in cells]
        ys = [c[1] for c in cells]
        margin = int(1 / resolution)

        expand_left   = max(0, margin - min(xs))
        expand_right  = max(0, max(xs) - w + margin)
        expand_top    = max(0, margin - min(ys))
        expand_bottom = max(0, max(ys) - h + margin)

        if not (expand_left or expand_right or expand_top or expand_bottom):
            return grid, origin

        grid = np.pad(
            grid,
            ((expand_top, expand_bottom), (expand_left, expand_right)),
            mode='constant',
            constant_values=0
        )

        origin = Pose2D(
            origin.x - expand_left * resolution,
            origin.y - expand_top * resolution,
            origin.theta
        )
        return grid, origin

    def expand_map_if_needed(self, poses: list) -> None:
        self.grid, self.origin = Map._expand_grid(
            self.grid, self.origin, self.resolution, poses)

    def get_real_coordinate(self, grid_pose: Pose2D) -> Pose2D:
        real_x = grid_pose.x * self.resolution + self.origin.x
        real_y = grid_pose.y * self.resolution + self.origin.y
        return Pose2D(real_x, real_y, grid_pose.theta)

    def get_grid_coordinate(self, real_pose: Pose2D) -> Pose2D:
        grid_x = int((real_pose.x - self.origin.x) / self.resolution)
        grid_y = int((real_pose.y - self.origin.y) / self.resolution)
        return Pose2D(grid_x, grid_y, real_pose.theta)

    def get_real_trajectory(self, grid_path: list) -> list:
        return [self.get_real_coordinate(p) for p in grid_path]

    def get_grid(self) -> np.ndarray:
        return self.grid

    def is_valid_real_coordinate(self, pose: Pose2D) -> bool:
        grid_pose = self.get_grid_coordinate(pose)
        return (0 <= grid_pose.x < self.grid.shape[1] and
                0 <= grid_pose.y < self.grid.shape[0])

    def is_path_blocked(self, path, current_pose: Pose2D, lookahead_distance: float = 2.0,
                       obstacle_threshold: int = 90) -> bool:
        if path is None or path.is_empty():
            return False

        closest_idx = path.find_closest_point_index(current_pose)

        accumulated_dist = 0.0
        end_idx = closest_idx

        for i in range(closest_idx, len(path.waypoints) - 1):
            if accumulated_dist >= lookahead_distance:
                break
            p1 = path.waypoints[i]
            p2 = path.waypoints[i + 1]
            accumulated_dist += math.hypot(p2.x - p1.x, p2.y - p1.y)
            end_idx = i + 1

        radius_cells = int(Map.__DISTANCE_TRESHOLD / self.resolution) + 1

        for i in range(closest_idx, end_idx):
            waypoint = path.waypoints[i]

            grid_pose = self.get_grid_coordinate(waypoint)
            grid_x = int(grid_pose.x)
            grid_y = int(grid_pose.y)
            h, w = self.grid.shape

            if not (0 <= grid_x < w and 0 <= grid_y < h):
                continue

            for dx in range(-radius_cells, radius_cells + 1):
                for dy in range(-radius_cells, radius_cells + 1):
                    check_x = grid_x + dx
                    check_y = grid_y + dy

                    if not (0 <= check_x < w and 0 <= check_y < h):
                        continue

                    cell_value = self.grid[check_y, check_x]
                    if cell_value > obstacle_threshold:
                        return True

        return False

    def to_occupancy_grid(self, header=None) -> OccupancyGrid:
        msg = OccupancyGrid()

        if header:
            msg.header = header
        else:
            msg.header.frame_id = 'map'

        msg.info.resolution = self.resolution
        msg.info.width = self.grid.shape[1]
        msg.info.height = self.grid.shape[0]
        msg.info.origin.position.x = self.origin.x
        msg.info.origin.position.y = self.origin.y
        msg.info.origin.position.z = 0.0

        from tf_transformations import quaternion_from_euler
        q = quaternion_from_euler(0, 0, self.origin.theta)
        msg.info.origin.orientation.x = q[0]
        msg.info.origin.orientation.y = q[1]
        msg.info.origin.orientation.z = q[2]
        msg.info.origin.orientation.w = q[3]

        occupancy = np.where(self.grid >= 100, 100, 0).astype(np.int8)
        msg.data = occupancy.flatten().tolist()

        return msg

    def to_occupancy_grid_costmap(self, header=None) -> OccupancyGrid:
        msg = OccupancyGrid()

        if header:
            msg.header = header
        else:
            msg.header.frame_id = 'map'

        msg.info.resolution = self.resolution
        msg.info.width = self.grid.shape[1]
        msg.info.height = self.grid.shape[0]
        msg.info.origin.position.x = self.origin.x
        msg.info.origin.position.y = self.origin.y

        normalized = np.clip(self.grid, 0, 100).astype(np.int8)
        msg.data = normalized.flatten().tolist()

        return msg

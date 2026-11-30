#!/usr/bin/env python3
import math
import os
import numpy as np
from typing import List
from turtlebot3_navigation.navigation.core.pose2d import Pose2D
from turtlebot3_navigation.navigation.tools.rdp import rdp
from turtlebot3_navigation.navigation.tools.chaikin import chaikin
from turtlebot3_navigation.navigation.tools.bspline import bspline


class Path:
    
    def __init__(self, waypoints: List[Pose2D] = None):
        self._waypoints = waypoints if waypoints else []
    
    @property
    def waypoints(self) -> List[Pose2D]:
        return self._waypoints
    
    @waypoints.setter
    def waypoints(self, value: List[Pose2D]):
        self._waypoints = value if value else []
    
    def __len__(self) -> int:
        """Retorna número de waypoints"""
        return len(self._waypoints)
    
    def __getitem__(self, index: int) -> Pose2D:
        return self._waypoints[index]
    
    def __bool__(self) -> bool:
        return len(self._waypoints) > 0
    
    def is_empty(self) -> bool:
        return len(self._waypoints) == 0
    
    def get_length(self) -> float:
        if len(self._waypoints) < 2:
            return 0.0
        
        total = 0.0
        for i in range(len(self._waypoints) - 1):
            dx = self._waypoints[i + 1].x - self._waypoints[i].x
            dy = self._waypoints[i + 1].y - self._waypoints[i].y
            total += math.sqrt(dx**2 + dy**2)
        
        return total
    
    def find_closest_point_index(self, pose: Pose2D) -> int:
        waypoints = np.array([(p.x, p.y) for p in self._waypoints])

        # pose como vetor
        pose_vec = np.array([pose.x, pose.y])

        # diferença vetorial
        diff = waypoints - pose_vec

        dist_sq = np.sum(diff**2, axis=1)

        # índice do menor valor
        return int(np.argmin(dist_sq))
    
    def get_distance_to_goal(self, current_pose: Pose2D) -> float:
        if self.is_empty():
            return float('inf')
        
        goal = self._waypoints[-1]
        dx = goal.x - current_pose.x
        dy = goal.y - current_pose.y
        return math.sqrt(dx**2 + dy**2)
    
    def to_pose_list(self) -> List[Pose2D]:
        return self._waypoints.copy()
    
    def reduce_waypoints(self, epsilon: float = 0.05) -> None:
        pts = np.array([[p.x, p.y] for p in self.waypoints])
        reduced = rdp(pts, epsilon)
        self.waypoints = [Pose2D(x=float(p[0]), y=float(p[1]), theta=0.0) for p in reduced]

    def smooth_waypoints(self, iterations: int = 2) -> None:
        if len(self.waypoints) < 3:
            return
        pts = np.array([[p.x, p.y] for p in self.waypoints])
        smoothed = chaikin(pts, iterations)
        self.waypoints = [
            Pose2D(x=float(p[0]), y=float(p[1]), theta=self.waypoints[min(i, len(self.waypoints) - 1)].theta)
            for i, p in enumerate(smoothed)
        ]

    def smooth_bspline(self, sigma: float = 0.008, degree: int = 3,
                       n_out: int = None) -> None:
        if len(self.waypoints) < 3:
            return
        pts = np.array([[p.x, p.y] for p in self.waypoints])
        smoothed = bspline(pts, sigma, degree, n_out)
        self.waypoints = [Pose2D(x=float(p[0]), y=float(p[1]), theta=0.0) for p in smoothed]

    def to_npy(self, filename: str):
        directory = os.path.dirname(filename)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
        np.save(filename, np.array([[wp.x, wp.y, wp.theta] for wp in self._waypoints]))

    @classmethod
    def from_npy(cls, filename: str) -> 'Path':
        data = np.load(filename)
        waypoints = [Pose2D(x=float(row[0]), y=float(row[1]), theta=float(row[2])) for row in data]
        return cls(waypoints)

    def __repr__(self) -> str:
        if self.is_empty():
            return "Path(empty)"
        return f"Path({len(self._waypoints)} waypoints, length={self.get_length():.2f}m)"

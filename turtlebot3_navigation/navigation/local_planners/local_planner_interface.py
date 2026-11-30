from abc import ABC, abstractmethod
from turtlebot3_navigation.navigation.core.pose2d import Pose2D
from turtlebot3_navigation.navigation.core.path import Path
from turtlebot3_navigation.navigation.core.twist import Twist

class LocalPlannerInterface(ABC):

    def set_path(self, path: Path, current_pose: Pose2D | None = None) -> None:
        pass

    def reset(self) -> None:
        pass

    def set_obstacles(self, points) -> None:
        pass

    def set_velocity(self, linear_vel: float) -> None:
        pass

    def set_params(self, params: dict) -> None:
        pass

    @abstractmethod
    def compute_velocity(self, current_pose: Pose2D, path: Path) -> Twist:
        raise NotImplementedError

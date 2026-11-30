from typing import List, Tuple, Optional

from turtlebot3_navigation.navigation.global_planners.astar_planner.astar_finder_costmap import astar_finder_coastmap

from turtlebot3_navigation.navigation.core.map import Map
from turtlebot3_navigation.navigation.core.pose2d import Pose2D

class AStarPlanner:
    def compute_path(self, current: Pose2D, target: Pose2D, map: Map) -> Tuple[List[Pose2D], bool, Optional[Pose2D]]:
        # Validação
        if not map.is_valid_real_coordinate(current):
            # print(f"Current: {current}")
            self.path = []
            return self.path, False, None
        
        current_grid = map.get_grid_coordinate(current)
        target_grid = map.get_grid_coordinate(target)
    
        
        # # print(f"Current grid: {current_grid}, Target grid: {target_grid}")
        
        path_nodes, found, debug_nodes = astar_finder_coastmap(
            matrix=map.get_grid(),  # Usa o cost map!
            start_coords=(current_grid.y, current_grid.x),
            end_coords=(target_grid.y, target_grid.x),
            cost_threshold=50.0
        )
        
        if len(path_nodes) > 0:
            path_grid_coord = [Pose2D(node.x, node.y) for node in path_nodes]
            self.path = map.get_real_trajectory(path_grid_coord)
            
            if found:
                return self.path, True, None
            else:
                # Caminho parcial
                if debug_nodes:
                    last_node = debug_nodes[1]
                    last_grid_pose = Pose2D(last_node.x, last_node.y)
                    last_real_pose = map.get_real_coordinate(last_grid_pose)
                    return self.path, False, last_real_pose
                return self.path, False, None
        else:
            # print("No path found")
            self.path = []
            if debug_nodes:
                first_node, last_node = debug_nodes
                last_grid_pose = Pose2D(last_node.x, last_node.y)
                last_real_pose = map.get_real_coordinate(last_grid_pose)
                start_grid_pose = Pose2D(first_node.x, first_node.y)
                start_real_pose = map.get_real_coordinate(start_grid_pose)
                print(f"Busca inicio: {start_real_pose} e fim: {last_real_pose} e objetivo {target}")
                return self.path, False, last_real_pose
            
            return self.path, False, None
            
   

#!/usr/bin/env python3
from datetime import datetime

import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid, Path as NavPath, Odometry
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from std_msgs.msg import String

import tf2_ros
from tf2_geometry_msgs import do_transform_pose_stamped
from tf_transformations import euler_from_quaternion
import numpy as np

from turtlebot3_navigation.navigation.core.map import Map
from turtlebot3_navigation.navigation.core.pose2d import Pose2D
from turtlebot3_navigation.navigation.core.path import Path
from turtlebot3_navigation.navigation.global_planners.astar_planner.astar_planner import AStarPlanner

class GlobalPlannerNode(Node):
    def __init__(self):
        super().__init__('global_planner_node')
        
        self.map: Map = None
        self.current_pose_odom = None
        self.target_pose_odom = None
        self.planner = AStarPlanner()
        
        # Estado do planejamento
        self.current_path = None  # Path objeto com waypoints
        self.last_target_pose = None  # Último goal usado
        self._goal_active = False
        
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        
        # Subscribers
        self.sub_map = self.create_subscription(
            OccupancyGrid,
            '/nav/map',
            self.map_callback,
            2
        )
        
        self.sub_odom = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )
        
        self.sub_goal = self.create_subscription(
            PoseStamped,
            '/goal_pose',
            self.goal_callback,
            10
        )

        self.create_subscription(
            String,
            '/analysis/status',
            self._status_cb,
            10
        )

        # Publisher
        self.pub_path = self.create_publisher(NavPath, '/nav/path', 10)

        # Analysis publishers
        self.pub_analysis_raw    = self.create_publisher(NavPath, '/analysis/global/path_raw',    10)
        self.pub_analysis_smooth = self.create_publisher(NavPath, '/analysis/global/path_smooth', 10)

        self.get_logger().info('Global planner node initialized (using TF)')
    
    def map_callback(self, msg: OccupancyGrid):
        grid_data = self.occupancy_grid_to_binary(msg)
        origin = Pose2D(
            msg.info.origin.position.x,
            msg.info.origin.position.y,
            self.quaternion_to_yaw(msg.info.origin.orientation)
        )
        
        self.map = Map(grid_data, msg.info.resolution, origin)
        
        self.get_logger().debug(f'Map updated: {grid_data.shape}, origin: ({origin.x:.2f}, {origin.y:.2f})')
        
        if self._goal_active and self.current_path and self.target_pose_odom and self.current_pose_odom:
            self.compute_and_publish_path(force=True)

    def odom_callback(self, msg: Odometry):
        self.current_pose_odom = Pose2D(
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            self.quaternion_to_yaw(msg.pose.pose.orientation)
        )
    
    def goal_callback(self, msg: PoseStamped):
        new_target = Pose2D(
            msg.pose.position.x,
            msg.pose.position.y,
            self.quaternion_to_yaw(msg.pose.orientation)
        )
        
        self.target_pose_odom = new_target
        self.last_target_pose = new_target
        self._goal_active = True
        
        self.get_logger().info(
            f'New goal received in frame "{msg.header.frame_id}": '
            f'({self.target_pose_odom.x:.2f}, {self.target_pose_odom.y:.2f})'
        )
        
        if self.map and self.current_pose_odom:
            self.compute_and_publish_path(force=True)
        
    
    def transform_pose_to_map_frame(self, pose: Pose2D, source_frame: str = 'odom') -> Pose2D:
        transformed = Pose2D.transform_pose(pose, source_frame, 'map', self.tf_buffer, self)
        return transformed if transformed is not None else pose
    
    def _status_cb(self, msg: String):
        if msg.data == 'GOAL_REACHED':
            self._goal_active = False
            self.current_path = None
            self.get_logger().info('Goal reached — replanning suspended until next goal.')

    def compute_and_publish_path(self, force: bool = False):
        if self.map.is_path_blocked(self.current_path, self.current_pose_odom) and not force:
            self.get_logger().info('Current path is still valid, no replanning needed.')
            return
    
        self.get_logger().info('Computing global path...')
        
        current_in_map = self.transform_pose_to_map_frame(self.current_pose_odom, 'odom')
        target_in_map = self.transform_pose_to_map_frame(self.target_pose_odom, 'odom')
        
        self.get_logger().info(
            f'Transformed to map frame: '
            f'current=({current_in_map.x:.2f}, {current_in_map.y:.2f}), '
            f'target=({target_in_map.x:.2f}, {target_in_map.y:.2f})'
        )
        
        self.map.expand_map_if_needed([current_in_map, target_in_map])
        
        # Planeja no frame 'map'
        path_waypoints, found, failed_position = self.planner.compute_path(
            current_in_map,
            target_in_map,
            self.map
        )
        if(not found):
            if failed_position:
                self.get_logger().warn(
                    f'No path found. Stopped at: ({failed_position.x:.2f}, {failed_position.y:.2f})'
                )
            else:
                self.get_logger().warn('No path found')
            return 
        
        self._publish_analysis_path(path_waypoints, self.pub_analysis_raw)


        path = Path(path_waypoints)
        path.reduce_waypoints(0.05)

        self.current_path = path

        self._publish_analysis_path(path.waypoints, self.pub_analysis_smooth)
        self.get_logger().info(f'Path computed with {len(path.waypoints)} waypoints')

        
        # Armazena path atual
        self.last_target_pose = Pose2D(self.target_pose_odom.x, self.target_pose_odom.y, self.target_pose_odom.theta)
        
        
        nav_path = NavPath()
        nav_path.header.stamp = self.get_clock().now().to_msg()
        nav_path.header.frame_id = 'odom'
        
        for waypoint in path.waypoints:
            waypoint_odom = Pose2D.transform_pose(waypoint, 'map', 'odom', self.tf_buffer, self)
            
            if waypoint_odom is not None:
                pose_stamped = waypoint_odom.to_pose_stamped('odom', nav_path.header.stamp)
                nav_path.poses.append(pose_stamped)
            else:
                self.get_logger().warn(f'Failed to transform waypoint, using original')
                pose_stamped = waypoint.to_pose_stamped('odom', nav_path.header.stamp)
                nav_path.poses.append(pose_stamped)
        
        self.pub_path.publish(nav_path)
        self.get_logger().info(f'Published path with {len(nav_path.poses)} poses in frame "odom"')
    
    def _publish_analysis_path(self, waypoints, publisher):
        nav_path = NavPath()
        nav_path.header.stamp    = self.get_clock().now().to_msg()
        nav_path.header.frame_id = 'map'
        for wp in waypoints:
            p = wp.to_pose_stamped('map', nav_path.header.stamp)
            nav_path.poses.append(p)
        publisher.publish(nav_path)

    def occupancy_grid_to_binary(self, msg: OccupancyGrid):
        grid = np.array(msg.data, dtype=np.int8).reshape((msg.info.height, msg.info.width))
        return grid
    
    def quaternion_to_yaw(self, q):
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        return yaw


def main(args=None):
    rclpy.init(args=args)
    node = GlobalPlannerNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

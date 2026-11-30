#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid, Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseStamped, Pose, PoseStamped as PoseStampedMsg
from turtlebot3_navigation.navigation.core.pose2d import Pose2D
import numpy as np
from tf_transformations import euler_from_quaternion
import tf2_ros
import tf2_geometry_msgs
from rclpy.duration import Duration
from turtlebot3_navigation.navigation.core.map import Map


class MapNode(Node):
    def __init__(self):
        super().__init__('map_node')
        
        # Estado do nó
        self.current_pose: Pose2D = None  # em 'odom'
        self.target_pose: Pose2D = None   # em 'odom'
        self.initial_pose: PoseWithCovarianceStamped = None

        self.map: Map = None
        
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        
        # Subscribers
        self.sub_map = self.create_subscription(
            OccupancyGrid,
            '/map',
            self.map_callback,
            10
        )
        
        self.sub_odom = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )
        
        self.pub_initialpose = self.create_publisher(
            PoseWithCovarianceStamped,
            '/initialpose',
            10
        )

        
        self.sub_goal = self.create_subscription(
            PoseStamped,
            '/goal_pose',
            self.goal_callback,
            10
        )
        
        # Publisher
        self.pub_processed_map = self.create_publisher(
            OccupancyGrid,
            '/nav/map',
            10
        )

        self.pub_raw_map = self.create_publisher(
            OccupancyGrid,
            '/nav/map_raw',
            10
        )
        
        self.get_logger().info('Map node initialized')
    
    def odom_callback(self, msg: Odometry):
        self.current_pose = Pose2D.from_geometry_pose(msg.pose.pose)
        
        if self.initial_pose is None:
            self.initial_pose = msg.pose
        
        if self.initial_pose:
            initialpose_msg = PoseWithCovarianceStamped()
            initialpose_msg.header.frame_id = "odom"
            initialpose_msg.header.stamp = self.get_clock().now().to_msg()
            initialpose_msg.pose.pose.position.x = self.initial_pose.pose.position.x
            initialpose_msg.pose.pose.position.y = self.initial_pose.pose.position.y
            initialpose_msg.pose.pose.orientation.z = self.initial_pose.pose.orientation.z
            initialpose_msg.pose.pose.orientation.w = self.initial_pose.pose.orientation.w
            self.pub_initialpose.publish(initialpose_msg)
    
    def goal_callback(self, msg: PoseStamped):
        self.target_pose = Pose2D(
            msg.pose.position.x,
            msg.pose.position.y,
            self.quaternion_to_yaw(msg.pose.orientation)
        )
        self.get_logger().info(f'Goal pose received: ({self.target_pose.x:.2f}, {self.target_pose.y:.2f})')
    
    def quaternion_to_yaw(self, q):
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        return yaw
    
    def map_callback(self, msg: OccupancyGrid):
        # Converte dados do mapa
        map_data = np.array(msg.data).reshape((msg.info.height, msg.info.width))
        
        map_data = np.where(
            (map_data == -1) | (map_data == 255) | ((map_data >= 0) & (map_data <= 50)),
            0,  # livre
            1   # ocupado
        )
        
        if self.initial_pose is None and self.current_pose is not None:
            self.initial_pose = self.current_pose
        
        # Validação básica dos dados
        if msg.info.resolution is None:
            return
        
        if map_data is None or map_data.size == 0:
            return
        
        # Extrai orientação do mapa
        orientation_q = msg.info.origin.orientation
        quaternion = [orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w]
        _, _, theta = euler_from_quaternion(quaternion)
        
        map_origin = Pose2D(
            msg.info.origin.position.x,
            msg.info.origin.position.y,
            theta
        )
        
        current_pose_map = None
        target_pose_map = None
        
        if self.current_pose is not None:
            current_pose_map = Pose2D.transform_pose(self.current_pose, 'odom', 'map', 
                                                     self.tf_buffer, self)
        
        if self.target_pose is not None:
            target_pose_map = Pose2D.transform_pose(self.target_pose, 'odom', 'map', 
                                                    self.tf_buffer, self)
        
        poses = None
        if current_pose_map is not None and target_pose_map is not None:
            poses = [current_pose_map, target_pose_map]

        self.map = Map.from_occupancy_grid(
            occupancy_grid=map_data,
            origin=map_origin,
            resolution=msg.info.resolution,
            poses=poses,
        )
        
        nav_map_msg = self.map.to_occupancy_grid_costmap(header=msg.header)
        self.pub_processed_map.publish(nav_map_msg)

        self.pub_raw_map.publish(self.map.to_occupancy_grid(header=msg.header))


def main(args=None):
    rclpy.init(args=args)
    node = MapNode()
    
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

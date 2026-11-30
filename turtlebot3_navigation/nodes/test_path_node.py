#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path as NavPath
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Header

from turtlebot3_navigation.navigation.core.path import Path




class TestPathNode(Node):
    def __init__(self):
        super().__init__('test_path_node')

        self.path_file = (
            '/home/marcelo/workspace/ros2_ws/turtlebot3_ws/src/turtlebot3_navigation/turtlebot3_navigation/navigation/raw/path/path_20260217_232951.npy'
        )

        self.pub_path = self.create_publisher(NavPath, '/nav/path', 10)

        self.timer = self.create_timer(1.0, self.timer_callback)

        try:
            self.path = Path.from_npy(self.path_file)
            self.get_logger().info(
                f'Loaded path from {self.path_file} '
                f'({len(self.path.waypoints)} waypoints)'
            )
        except Exception as e:
            self.get_logger().error(f'Failed to load path: {e}')
            self.path = None

    def timer_callback(self):
        if self.path is None or self.path.is_empty():
            return

        msg = NavPath()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'odom'

        poses = []
        for wp in self.path.waypoints:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = wp.x
            ps.pose.position.y = wp.y
            ps.pose.position.z = 0.0

            from tf_transformations import quaternion_from_euler
            q = quaternion_from_euler(0.0, 0.0, wp.theta)
            ps.pose.orientation.x = q[0]
            ps.pose.orientation.y = q[1]
            ps.pose.orientation.z = q[2]
            ps.pose.orientation.w = q[3]

            poses.append(ps)

        msg.poses = poses
        self.pub_path.publish(msg)
        self.get_logger().info(
            f'Published mock path with {len(msg.poses)} poses on /nav/path'
        )


def main(args=None):
    rclpy.init(args=args)
    node = TestPathNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
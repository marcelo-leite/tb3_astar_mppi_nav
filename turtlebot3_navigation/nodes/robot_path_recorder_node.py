#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path as NavPath, Odometry
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Header

from turtlebot3_navigation.navigation.core.pose2d import Pose2D
from turtlebot3_navigation.navigation.core.path import Path


class RobotPathRecorderNode(Node):
    def __init__(self):
        super().__init__('robot_path_recorder_node')

        # Estado
        self.path = Path()
        self.last_pose: Pose2D | None = None
        self.min_distance = 0.01  # metros

        # Subscriber de odometria
        self.sub_odom = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            50
        )

        # Publisher de Path
        self.pub_path = self.create_publisher(
            NavPath,
            '/robot/path',
            10
        )

        self.timer = self.create_timer(0.2, self.publish_path)  # 5 Hz

        self.get_logger().info('RobotPathRecorderNode initialized, recording /odom to /robot/path')

    def odom_callback(self, msg: Odometry):
        pose = Pose2D.from_geometry_pose(msg.pose.pose)

        if self.last_pose is None:
            self.path.waypoints.append(pose)
            self.last_pose = pose
            return

        dx = pose.x - self.last_pose.x
        dy = pose.y - self.last_pose.y
        dist_sq = dx * dx + dy * dy
        if dist_sq < self.min_distance * self.min_distance:
            return

        self.path.waypoints.append(pose)
        self.last_pose = pose

    def publish_path(self):
        if self.path.is_empty():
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

            # Só yaw, sem rolagem/pitch
            from tf_transformations import quaternion_from_euler
            q = quaternion_from_euler(0.0, 0.0, wp.theta)
            ps.pose.orientation.x = q[0]
            ps.pose.orientation.y = q[1]
            ps.pose.orientation.z = q[2]
            ps.pose.orientation.w = q[3]

            poses.append(ps)

        msg.poses = poses
        self.pub_path.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = RobotPathRecorderNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

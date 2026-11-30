#!/usr/bin/env python3
import math

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from std_msgs.msg import String


class GoalPublisherNode(Node):

    def __init__(self):
        super().__init__('goal_publisher_node')

        self.declare_parameter('goal_x', 2.55)
        self.declare_parameter('goal_y', 2.55)
        self.declare_parameter('goal_yaw', 0.0)
        self.declare_parameter('goal_frame', 'odom')
        self.declare_parameter('settle', 3.0)
        self.declare_parameter('retry_period', 5.0)
        self.declare_parameter('max_attempts', 10)

        self._goal_x = float(self.get_parameter('goal_x').value)
        self._goal_y = float(self.get_parameter('goal_y').value)
        self._goal_yaw = float(self.get_parameter('goal_yaw').value)
        self._frame = str(self.get_parameter('goal_frame').value)
        self._settle = float(self.get_parameter('settle').value)
        self._retry_period = float(self.get_parameter('retry_period').value)
        self._max_attempts = int(self.get_parameter('max_attempts').value)

        self._have_odom = False
        self._have_map = False
        self._ready_since = None
        self._last_pub = None
        self._attempts = 0
        self._started = False

        self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self.create_subscription(OccupancyGrid, '/nav/map', self._map_cb, 1)
        self.create_subscription(String, '/analysis/status', self._status_cb, 10)

        self.pub_goal = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self._timer = self.create_timer(0.5, self._tick)

        self.get_logger().info(
            f'Goal automatico ({self._goal_x:.3f}, {self._goal_y:.3f}, '
            f'{self._goal_yaw:.3f} rad) no frame "{self._frame}" — '
            f'aguardando /odom e /nav/map')

    def _odom_cb(self, _msg: Odometry):
        self._have_odom = True

    def _map_cb(self, _msg: OccupancyGrid):
        self._have_map = True

    def _status_cb(self, msg: String):
        if msg.data == 'GOAL_START':
            self._started = True

    def _tick(self):
        if self._started:
            self.get_logger().info('GOAL_START recebido — publicacao encerrada')
            self._timer.cancel()
            return

        if not (self._have_odom and self._have_map):
            return

        now = self.get_clock().now()
        if self._ready_since is None:
            self._ready_since = now
            return

        if (now - self._ready_since).nanoseconds / 1e9 < self._settle:
            return

        if (self._last_pub is not None
                and (now - self._last_pub).nanoseconds / 1e9 < self._retry_period):
            return

        if self._attempts >= self._max_attempts:
            self.get_logger().error(
                f'Sem GOAL_START apos {self._attempts} tentativas — desistindo')
            self._timer.cancel()
            return

        self._attempts += 1
        self._last_pub = now
        self.pub_goal.publish(self._goal_msg())
        self.get_logger().info(
            f'Goal publicado (tentativa {self._attempts}/{self._max_attempts})')

    def _goal_msg(self) -> PoseStamped:
        msg = PoseStamped()
        msg.header.frame_id = self._frame
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = self._goal_x
        msg.pose.position.y = self._goal_y
        msg.pose.orientation.z = math.sin(self._goal_yaw / 2.0)
        msg.pose.orientation.w = math.cos(self._goal_yaw / 2.0)
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = GoalPublisherNode()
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

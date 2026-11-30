#!/usr/bin/env python3
import math
import time
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path as NavPath, Odometry
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist, PoseStamped
from std_msgs.msg import Float32MultiArray, String
from turtlebot3_navigation.navigation.core.pose2d import Pose2D
from turtlebot3_navigation.navigation.core.path import Path
import numpy as np

from turtlebot3_navigation.navigation.local_planners.mppi_planner import MPPIPlanner


class LocalPlannerNode(Node):
    def __init__(self):
        super().__init__('local_planner_node')

        self.current_pose = None
        self.global_path = None
        self.planner = MPPIPlanner()

        self.declare_parameter('seed', 0)
        seed = int(self.get_parameter('seed').value)
        self.planner.set_params({'seed': seed})
        self.get_logger().info(f'MPPI seed: {seed}')

        self._latest_debug = None
        self._navigating = False 
        self._nav_start = None

        self.sub_path = self.create_subscription(
            NavPath, '/nav/path', self.path_callback, 10)
        self.sub_odom = self.create_subscription(
            Odometry, '/odom', self.odom_callback, 10)
        self.sub_scan = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)

        self.pub_cmd_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_status  = self.create_publisher(String, '/analysis/status', 10)

        self.pub_cmd = self.create_publisher(
            Float32MultiArray, '/analysis/mppi/cmd', 10)
        self.pub_debug = self.create_publisher(
            Float32MultiArray, '/analysis/mppi/debug', 1)

        self.declare_parameter('mppi_viz_enabled', True)
        self.declare_parameter('mppi_viz_rate',    10.0)
        self.declare_parameter('mppi_viz_frame',   'odom')

        self.pub_best_traj = self.create_publisher(
            NavPath, '/nav/mppi/best_traj', 1)

        self._latest_debug_pose = None

        self.timer           = self.create_timer(0.1, self.control_loop)
        self._analysis_timer = self.create_timer(1.0,  self._publish_analysis)

        viz_rate = float(self.get_parameter('mppi_viz_rate').value)
        if bool(self.get_parameter('mppi_viz_enabled').value) and viz_rate > 0.0:
            self._viz_timer = self.create_timer(1.0 / viz_rate, self._publish_mppi_viz)
            self.get_logger().info(f'MPPI viz enabled at {viz_rate:.1f} Hz')
        else:
            self._viz_timer = None

        self.get_logger().info('Local planner node initialized')

    def stop_robot(self):
        self.pub_cmd_vel.publish(Twist())

    def _arr_msg(self, arr: np.ndarray) -> Float32MultiArray:
        msg = Float32MultiArray()
        msg.data = arr.flatten().astype(np.float32).tolist()
        return msg

    def scan_callback(self, msg: LaserScan):
        try:
            ranges = np.array(msg.ranges, dtype=np.float32)
            angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment
            valid  = np.isfinite(ranges) & (ranges > 0.01) & (ranges < msg.range_max)
            ranges = ranges[valid]
            angles = angles[valid]

            if len(ranges) == 0 or self.current_pose is None:
                self.planner.set_obstacles(None)
                return

            cos_h = math.cos(self.current_pose.theta)
            sin_h = math.sin(self.current_pose.theta)
            lx    = ranges * np.cos(angles)
            ly    = ranges * np.sin(angles)
            ox    = self.current_pose.x + cos_h * lx - sin_h * ly
            oy    = self.current_pose.y + sin_h * lx + cos_h * ly

            max_relevant = 10
            dx     = ox - self.current_pose.x
            dy     = oy - self.current_pose.y
            nearby = (dx * dx + dy * dy) < (max_relevant ** 2)

            if np.any(nearby):
                self.planner.set_obstacles(np.column_stack((ox[nearby], oy[nearby])))
            else:
                self.planner.set_obstacles(None)

        except Exception as e:
            self.get_logger().error(f'Erro no scan: {e}')

    def path_callback(self, msg: NavPath):
        try:
            waypoints = []
            for pose_stamped in msg.poses:
                pose = Pose2D(
                    pose_stamped.pose.position.x,
                    pose_stamped.pose.position.y,
                    self.quaternion_to_yaw(pose_stamped.pose.orientation)
                )
                waypoints.append(pose)

            self.global_path = Path(waypoints)
            if not self._navigating:
                self.planner.reset()
            self.planner.set_path(self.global_path, self.current_pose)
            self.get_logger().info(f'Caminho recebido: {len(waypoints)} pontos')

            if not self._navigating:
                self._navigating = True
                self._nav_start = time.perf_counter()
                status = String()
                status.data = 'GOAL_START'
                self.pub_status.publish(status)

        except Exception as e:
            self.get_logger().error(f'Erro no path: {e}')
            self.stop_robot()

    def odom_callback(self, msg: Odometry):
        try:
            self.current_pose = Pose2D(
                msg.pose.pose.position.x,
                msg.pose.pose.position.y,
                self.quaternion_to_yaw(msg.pose.pose.orientation)
            )
            self.planner.set_velocity(msg.twist.twist.linear.x)
        except Exception as e:
            self.get_logger().error(f'Erro no odom: {e}')
            self.stop_robot()

    def control_loop(self):
        try:
            inittime = time.perf_counter()

            if self.current_pose is None or self.global_path is None or self.global_path.is_empty():
                return

            distance_to_goal = self.global_path.get_distance_to_goal(self.current_pose)

            if distance_to_goal < self.planner.goal_tolerance:
                self.stop_robot()
                self.get_logger().info('Goal reached')

                status = String()
                status.data = 'GOAL_REACHED'
                self.pub_status.publish(status)

                self.global_path = None
                self._navigating = False
                self._nav_start = None
                return

            twist, debug = self.planner.compute_velocity(self.current_pose, self.global_path)
            if debug is not None:
                self._latest_debug      = debug
                self._latest_debug_pose = self.current_pose

            cmd_vel = Twist()
            cmd_vel.linear.x  = float(twist.linear.x)
            cmd_vel.linear.y  = float(twist.linear.y)
            cmd_vel.linear.z  = float(twist.linear.z)
            cmd_vel.angular.x = float(twist.angular.x)
            cmd_vel.angular.y = float(twist.angular.y)
            cmd_vel.angular.z = float(twist.angular.z)
            self.pub_cmd_vel.publish(cmd_vel)
            self.pub_cmd.publish(self._arr_msg(
                np.array([cmd_vel.linear.x, cmd_vel.angular.z], dtype=np.float32)))

            elapsed = (time.perf_counter() - inittime) * 1e3
            total = 0.0 if self._nav_start is None else time.perf_counter() - self._nav_start
            mins, secs = divmod(round(total, 1), 60.0)
            self.get_logger().info(
                f'ESTATISTICAS LOCAL PLANNER: {elapsed:.3f} ms  '
                f'TEMPO TOTAL: {int(mins):02d}:{secs:04.1f}  '
                f'vx: {cmd_vel.linear.x:+.3f} m/s  wz: {cmd_vel.angular.z:+.3f} rad/s')
            self.get_logger().info(f'{self.planner.v_des:+.3f}')

        except Exception as e:
            self.get_logger().error(f'Erro no loop de controle: {e}')
            self.stop_robot()

    def _publish_analysis(self):
        if self._latest_debug is None or self._latest_debug_pose is None:
            return
        try:
            d = self._latest_debug

            bv = np.asarray(d['best_v_traj'], dtype=np.float32)   # (N,)
            bw = np.asarray(d['best_w_traj'], dtype=np.float32)   # (N,)
            pose = self._latest_debug_pose
            sv = np.asarray(d['v_traj'],  dtype=np.float32)   # (S, N)
            sw = np.asarray(d['w_traj'],  dtype=np.float32)   # (S, N)
            wt = np.asarray(d['weights'], dtype=np.float32)   # (S,)
            ct = np.asarray(d['costs'],   dtype=np.float32)   # (S,)
            S, N = sv.shape
            payload = np.concatenate([
                np.array([S, N, pose.x, pose.y, pose.theta], dtype=np.float32),
                sv.ravel(), sw.ravel(), wt, ct, bv, bw,
            ])
            self.pub_debug.publish(self._arr_msg(payload))
        except Exception as e:
            self.get_logger().error(f'Erro no publish_analysis: {e}')

    def _publish_mppi_viz(self):
        if self._latest_debug is None or self._latest_debug_pose is None:
            return
        if not self._navigating:
            return
        if self.pub_best_traj.get_subscription_count() == 0:
            return
        try:
            d     = self._latest_debug
            pose  = self._latest_debug_pose
            frame = str(self.get_parameter('mppi_viz_frame').value)
            stamp = self.get_clock().now().to_msg()

            bx, by = self._rollout_xy(
                pose,
                np.asarray(d['best_v_traj'], dtype=np.float64)[None, :],
                np.asarray(d['best_w_traj'], dtype=np.float64)[None, :])
            self.pub_best_traj.publish(self._traj_path_msg(bx[0], by[0], stamp, frame))

        except Exception as e:
            self.get_logger().error(f'Erro no publish_mppi_viz: {e}')

    def _rollout_xy(self, pose: Pose2D, v_traj: np.ndarray, w_traj: np.ndarray):
        dt      = self.planner.dt
        th_post = pose.theta + np.cumsum(w_traj, axis=1) * dt
        th_pre  = th_post - w_traj * dt
        x = pose.x + np.cumsum(v_traj * np.cos(th_pre), axis=1) * dt
        y = pose.y + np.cumsum(v_traj * np.sin(th_pre), axis=1) * dt
        k = x.shape[0]
        return (np.hstack((np.full((k, 1), pose.x), x)),
                np.hstack((np.full((k, 1), pose.y), y)))

    @staticmethod
    def _traj_path_msg(x: np.ndarray, y: np.ndarray, stamp, frame) -> NavPath:
        msg = NavPath()
        msg.header.stamp    = stamp
        msg.header.frame_id = frame

        n = x.shape[0]
        if n == 0:
            return msg

        if n > 1:
            yaws = np.arctan2(np.diff(y), np.diff(x))
            yaws = np.append(yaws, yaws[-1])
        else:
            yaws = np.zeros(1)

        for i in range(n):
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x    = float(x[i])
            ps.pose.position.y    = float(y[i])
            ps.pose.orientation.z = float(math.sin(yaws[i] / 2.0))
            ps.pose.orientation.w = float(math.cos(yaws[i] / 2.0))
            msg.poses.append(ps)

        return msg

    def quaternion_to_yaw(self, q):
        from tf_transformations import euler_from_quaternion
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        return yaw


def main(args=None):
    rclpy.init(args=args)
    node = LocalPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        if rclpy.ok():
            node.stop_robot()
    except Exception as e:
        node.get_logger().error(f'Erro inesperado: {e}')
        if rclpy.ok():
            node.stop_robot()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

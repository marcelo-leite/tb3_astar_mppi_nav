#!/usr/bin/env python3

import json
import math
import os
import signal
from datetime import datetime
from pathlib import Path as FsPath

import numpy as np
import rclpy
import tf2_ros
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from nav_msgs.msg import Path as NavPath
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray, String

from tf_transformations import euler_from_quaternion
from turtlebot3_navigation.navigation.local_planners.mppi_planner import MPPIPlanner
from turtlebot3_navigation.navigation.local_planners import mppi_planner as _mppi_mod

_mppi = MPPIPlanner()
_MPPI_PARAMS = {
    'q_r':            _mppi.q_r,
    'q_term':         _mppi.q_term,
    'q_head':         _mppi.q_head,
    'q_obs':          _mppi.q_obs,
    'q_constraint':   _mppi.q_constraint,
    'q_forward':      _mppi.q_forward,
    'q_speed':        _mppi.q_speed,
    'v_des':          _mppi.v_des,
    'd_obs_max':      _mppi.d_obs_max,
    'collision_cost': _mppi.collision_cost,
    'beta_decay':     _mppi.beta_decay,
    'robot_radius':   _mppi.robot_radius,
    'sigma_v':        _mppi.sigma_v,
    'sigma_w':        _mppi.sigma_w,
    'gamma':          _mppi.gamma,
    'pa_max_angle':   _mppi.pa_max_angle,
    'GOAL_TOL':       _mppi.goal_tolerance,
    'DT':             _mppi_mod._DT,
    'N':              _mppi_mod._N,
    'N_SAMPLES':      _mppi.n_samples,
    'LAMBDA':         _mppi.lamda,
    'MAX_V':          _mppi_mod._MAX_V,
    'MIN_V':          _mppi_mod._MIN_V,
    'MAX_W':          _mppi_mod._MAX_W,
    'SGF_WINDOW':     _mppi.sgf_window,
    'SGF_ORDER':      _mppi.sgf_order,
}

_LOG_DIR  = FsPath(__file__).resolve().parents[1] / 'navigation' / 'raw' / 'nav_logs'
_GOAL_TOL = _mppi.goal_tolerance


class AnalysisCollectorNode(Node):

    def __init__(self):
        super().__init__('analysis_collector_node')

        self.declare_parameter('log_root', str(_LOG_DIR))
        self.declare_parameter('batch', '')
        self.declare_parameter('collection', 0)

        self._log_root = FsPath(str(self.get_parameter('log_root').value))
        os.makedirs(self._log_root, exist_ok=True)

        batch = str(self.get_parameter('batch').value).strip()
        self._batch_dir = self._log_root / (
            batch or f'run_{datetime.now().strftime("%Y%m%d_%H%M%S")}')
        self._collection = int(self.get_parameter('collection').value)

        self._active        = False
        self._session_id    = 0
        self._session_start = None
        self._goal_pose      = None   
        self._goal_pose_odom = None  

        self._path_raw_list    = []
        self._path_raw_ts      = []
        self._path_smooth_list = []
        self._path_smooth_ts   = []

        self._ts_buf    = []
        self._pose_buf      = []
        self._pose_odom_buf = []
        self._cmap_buf      = []
        self._cmap_orig_buf = []
        self._raw_buf       = []
        self._cmd_buf   = []   

        self._cmd_fast_buf    = []   
        self._cmd_fast_ts     = []
        self._twist_odom_buf  = []  
        self._twist_odom_ts   = []
        self._tf_buf    = []   
        self._scan_buf     = []   
        self._scan_ts_buf  = []  
        self._mppi_buf  = []  

        self._latest_pose_odom   = None
        self._latest_cmap_grid   = None
        self._latest_raw_grid    = None
        self._latest_cmap_origin = None
        self._latest_cmap_res    = None
        self._latest_cmd         = None   
        self._latest_mppi        = None   
        self._latest_scan        = None   
        self._latest_scan_stamp  = None
        self._scan_meta          = None   
        self._scan_frame         = None

        self.tf_buffer   = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.create_subscription(PoseStamped,       '/goal_pose',                   self._goal_cb,       10)
        self.create_subscription(Odometry,          '/odom',                        self._odom_cb,       10)
        self.create_subscription(OccupancyGrid,     '/nav/map',                     self._map_cb,        1)
        self.create_subscription(OccupancyGrid,     '/nav/map_raw',                 self._raw_map_cb,    1)
        self.create_subscription(NavPath,           '/analysis/global/path_raw',    self._path_raw_cb,   10)
        self.create_subscription(NavPath,           '/analysis/global/path_smooth', self._path_smooth_cb,10)
        self.create_subscription(String,            '/analysis/status',             self._status_cb,     10)
        self.create_subscription(Float32MultiArray, '/analysis/mppi/cmd',           self._cmd_cb,        10)
        self.create_subscription(Float32MultiArray, '/analysis/mppi/debug',         self._debug_cb,       1)
        self.create_subscription(LaserScan,         '/scan',                        self._scan_cb,        1)

        self._timer = self.create_timer(1.0, self._collect_tick)
        self.get_logger().info(f'Analysis collector ready saving to {self._batch_dir}')

    def _stamp_time(self, stamp) -> float:
        if self._session_start is None:
            return 0.0
        return (Time.from_msg(stamp) - self._session_start).nanoseconds / 1e9

    def _session_time(self) -> float:
        if self._session_start is None:
            return 0.0
        return (self.get_clock().now() - self._session_start).nanoseconds / 1e9


    def _goal_cb(self, msg: PoseStamped):
        yaw = self._quat_to_yaw(msg.pose.orientation)
        self._goal_pose_odom = np.array([msg.pose.position.x, msg.pose.position.y, yaw])
        self._goal_pose = self._to_map(self._goal_pose_odom, self._lookup_map_odom())

    def _odom_cb(self, msg: Odometry):
        yaw = self._quat_to_yaw(msg.pose.pose.orientation)
        self._latest_pose_odom = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            yaw,
        ])
        if self._active:
            self._twist_odom_buf.append([msg.twist.twist.linear.x,
                                         msg.twist.twist.angular.z])
            self._twist_odom_ts.append(self._stamp_time(msg.header.stamp))

    def _scan_cb(self, msg: LaserScan):
        self._latest_scan       = np.array(msg.ranges, dtype=np.float32)
        self._latest_scan_stamp = msg.header.stamp
        self._scan_meta         = np.array([msg.angle_min, msg.angle_increment,
                                            msg.range_min, msg.range_max], dtype=np.float64)
        self._scan_frame        = msg.header.frame_id

    def _map_cb(self, msg: OccupancyGrid):
        grid = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        yaw  = self._quat_to_yaw(msg.info.origin.orientation)
        self._latest_cmap_grid   = grid
        self._latest_cmap_origin = np.array([msg.info.origin.position.x,
                                             msg.info.origin.position.y, yaw])
        self._latest_cmap_res    = msg.info.resolution

    def _raw_map_cb(self, msg: OccupancyGrid):
        self._latest_raw_grid = np.array(
            msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)

    def _path_raw_cb(self, msg: NavPath):
        if not self._active:
            return
        t = (self.get_clock().now() - self._session_start).nanoseconds / 1e9
        self._path_raw_list.append(self._path_to_array(msg))
        self._path_raw_ts.append(t)

    def _path_smooth_cb(self, msg: NavPath):
        if not self._active:
            return
        t = (self.get_clock().now() - self._session_start).nanoseconds / 1e9
        self._path_smooth_list.append(self._path_to_array(msg))
        self._path_smooth_ts.append(t)

    def _status_cb(self, msg: String):
        if msg.data == 'GOAL_START':
            self._start_session()
        elif msg.data == 'GOAL_REACHED' and self._active:
            self._collect_tick()
            self._finish_session('reached')
        elif msg.data.startswith('GOAL_ABORT') and self._active:
            reason = msg.data.split(':', 1)[1] if ':' in msg.data else 'aborted'
            self._finish_session(reason)

    def _cmd_cb(self, msg: Float32MultiArray):
        self._latest_cmd = np.array(msg.data, dtype=np.float32)
        if self._active and len(msg.data) >= 2:
            self._cmd_fast_buf.append([float(msg.data[0]), float(msg.data[1])])
            self._cmd_fast_ts.append(self._session_time())

    def _debug_cb(self, msg: Float32MultiArray):
        data = np.asarray(msg.data, dtype=np.float32)
        if data.size < 5:
            return
        S, N = int(data[0]), int(data[1])
        need = 3 + 2 * S * N + 2 * S + 2 * N
        if S <= 0 or N <= 0 or data.size < 2 + need:
            return
        o = 2
        pose = data[o:o + 3].astype(np.float64); o += 3
        sv = data[o:o + S * N].reshape(S, N); o += S * N
        sw = data[o:o + S * N].reshape(S, N); o += S * N
        w  = data[o:o + S]; o += S
        c  = data[o:o + S]; o += S
        bv = data[o:o + N]; o += N
        bw = data[o:o + N]; o += N
        self._latest_mppi = {'sv': sv, 'sw': sw, 'w': w, 'c': c, 'bv': bv, 'bw': bw,
                             'pose': pose, 'tf': self._lookup_map_odom()}


    def _start_session(self):
        if self._active:
            self.get_logger().info('New goal while session active saving previous session')
            self._finish_session('superseded')

        self._active        = True
        self._session_id   += 1
        self._session_start = self.get_clock().now()

        self._path_raw_list    = []
        self._path_raw_ts      = []
        self._path_smooth_list = []
        self._path_smooth_ts   = []

        self._ts_buf        = []
        self._pose_buf      = []
        self._pose_odom_buf = []
        self._cmap_buf      = []
        self._cmap_orig_buf = []
        self._raw_buf       = []
        self._cmd_buf       = []
        self._cmd_fast_buf    = []
        self._cmd_fast_ts     = []
        self._twist_odom_buf  = []
        self._twist_odom_ts   = []
        self._tf_buf        = []
        self._mppi_buf      = []
        self._scan_buf      = []
        self._scan_ts_buf   = []
        self._latest_cmd    = None
        self._latest_mppi   = None

        self.get_logger().info(
            f'Session {self._session_id} started '
            f'goal=({self._goal_pose[0]:.2f},{self._goal_pose[1]:.2f})')

    def _collect_tick(self):
        if not self._active:
            return

        if self._latest_pose_odom is not None and self._goal_pose_odom is not None:
            dx = self._latest_pose_odom[0] - self._goal_pose_odom[0]
            dy = self._latest_pose_odom[1] - self._goal_pose_odom[1]
            if math.hypot(dx, dy) < _GOAL_TOL:
                self.get_logger().info('Goal reached (distance fallback) saving session')
                self._finish_session('reached')
                return

        elapsed = (self.get_clock().now() - self._session_start).nanoseconds / 1e9
        self._ts_buf.append(elapsed)

        if self._latest_mppi is not None:
            pose_odom   = self._latest_mppi['pose'].copy()
            tf_map_odom = self._latest_mppi['tf'].copy()
        else:
            pose_odom   = (self._latest_pose_odom.copy()
                           if self._latest_pose_odom is not None else np.full(3, np.nan))
            tf_map_odom = self._lookup_map_odom()
        self._pose_odom_buf.append(pose_odom)
        self._tf_buf.append(tf_map_odom)
        self._pose_buf.append(self._to_map(pose_odom, tf_map_odom))

        if self._latest_cmap_grid is not None:
            self._cmap_buf.append(self._latest_cmap_grid.copy())
            self._cmap_orig_buf.append(self._latest_cmap_origin.copy())
        else:
            self._cmap_buf.append(None)
            self._cmap_orig_buf.append(np.full(3, np.nan))

        self._raw_buf.append(
            self._latest_raw_grid.copy() if self._latest_raw_grid is not None else None)

        self._scan_buf.append(
            self._latest_scan.copy() if self._latest_scan is not None else None)
        self._scan_ts_buf.append(
            self._stamp_time(self._latest_scan_stamp)
            if self._latest_scan_stamp is not None else np.nan)

        self._cmd_buf.append(
            self._latest_cmd.copy() if self._latest_cmd is not None
            else np.full(2, np.nan, dtype=np.float32))

        self._mppi_buf.append(self._latest_mppi)

    def finalize(self, outcome: str = 'interrupted'):
        if not self._active:
            return
        try:
            self._finish_session(outcome)
        except Exception as e:
            print(f'[analysis_collector] falha salvar sessao encerramento: {e}')

    def _finish_session(self, outcome: str):
        if not self._active:
            return
        self._active = False
        self._save_session(outcome)

    def _next_collection_dir(self) -> FsPath:
        if self._collection <= 0:
            used = [int(d.name[1:]) for d in self._batch_dir.glob('c*')
                    if d.is_dir() and d.name[1:].isdigit()]
            self._collection = max(used, default=0) + 1
        return self._batch_dir / f'c{self._collection}'

    def _save_session(self, outcome: str = 'unknown'):
        if not self._ts_buf:
            self.get_logger().warn(
                f'Session {self._session_id} collected no ticks, skipping save')
            return

        session_dir = self._next_collection_dir()
        session_dir.mkdir(parents=True, exist_ok=True)
        filename      = session_dir / 'session.npz'
        filename_fast = session_dir / 'highrate.npz'

        def _stack_grids(buf):
            valid = [c for c in buf if c is not None]
            if not valid:
                return np.empty((0,), dtype=np.int8)
            H = max(c.shape[0] for c in valid)
            W = max(c.shape[1] for c in valid)
            arr = np.zeros((len(buf), H, W), dtype=np.int8)
            for i, c in enumerate(buf):
                if c is not None:
                    arr[i, :c.shape[0], :c.shape[1]] = c
            return arr

        def _stack_scans(buf):
            R = next((v.size for v in buf if v is not None), 0)
            if R == 0:
                return np.empty((0,), dtype=np.float32)
            arr = np.full((len(buf), R), np.nan, dtype=np.float32)
            for i, v in enumerate(buf):
                if v is not None and v.size == R:
                    arr[i] = v
            return arr

        cmap_arr = _stack_grids(self._cmap_buf)
        raw_arr  = _stack_grids(self._raw_buf)
        scan_arr = _stack_scans(self._scan_buf)

        cmd_arr   = np.array(self._cmd_buf,   dtype=np.float32)   # (T, 2) [v, omega]

        T_ticks  = len(self._mppi_buf)
        shape_sn = next((m['sv'].shape for m in self._mppi_buf if m is not None), None)
        if shape_sn is not None:
            S, N = shape_sn

            def _stack(key, per_shape):
                out = np.full((T_ticks, *per_shape), np.nan, dtype=np.float32)
                for i, m in enumerate(self._mppi_buf):
                    if m is not None:
                        out[i] = m[key]
                return out

            samples_v   = _stack('sv', (S, N))
            samples_w   = _stack('sw', (S, N))
            weights     = _stack('w',  (S,))
            costs       = _stack('c',  (S,))
            best_v_traj = _stack('bv', (N,))
            best_w_traj = _stack('bw', (N,))
        else:
            samples_v = samples_w = np.empty((0,), dtype=np.float32)
            weights = costs = best_v_traj = best_w_traj = np.empty((0,), dtype=np.float32)

        np.savez_compressed(
            filename,
            goal_pose               = self._goal_pose if self._goal_pose is not None else np.full(3, np.nan),
            params                  = np.array([_MPPI_PARAMS], dtype=object),
            outcome                 = np.array(outcome),
            global_path_raw_list    = np.array(self._path_raw_list,    dtype=object),
            global_path_raw_ts      = np.array(self._path_raw_ts),
            global_path_smooth_list = np.array(self._path_smooth_list, dtype=object),
            global_path_replan_ts   = np.array(self._path_smooth_ts),
            timestamps              = np.array(self._ts_buf),
            robot_poses             = np.array(self._pose_buf),
            robot_poses_odom        = np.array(self._pose_odom_buf),
            costmap_grid            = cmap_arr,
            occupancy_grid          = raw_arr,
            costmap_origin          = np.array(self._cmap_orig_buf),
            costmap_resolution      = np.float32(self._latest_cmap_res or 0.05),
            scan_ranges             = scan_arr,
            scan_ts                 = np.array(self._scan_ts_buf),
            scan_meta               = (self._scan_meta if self._scan_meta is not None
                                       else np.full(4, np.nan)),
            scan_frame              = np.array(self._scan_frame or ''),
            tf_map_odom             = np.array(self._tf_buf),
            cmd                     = cmd_arr,
            samples_v               = samples_v,    # (T, S, N)
            samples_w               = samples_w,    # (T, S, N)
            weights                 = weights,      # (T, S)
            costs                   = costs,        # (T, S)
            best_v_traj             = best_v_traj,  # (T, N)
            best_w_traj             = best_w_traj,  # (T, N)
        )
        np.savez_compressed(
            filename_fast,
            cmd_fast      = np.array(self._cmd_fast_buf,   dtype=np.float32),
            cmd_fast_ts   = np.array(self._cmd_fast_ts),
            twist_odom    = np.array(self._twist_odom_buf, dtype=np.float32),
            twist_odom_ts = np.array(self._twist_odom_ts),
        )

        self._write_run_meta(session_dir.name, outcome)
        self._collection += 1

        self.get_logger().info(
            f'Saved session {self._session_id} → {self._batch_dir.name}/{session_dir.name}/  '
            f'(outcome={outcome}, T={len(self._ts_buf)} ticks, '
            f'paths={len(self._path_smooth_list)}, '
            f'cmd_fast={len(self._cmd_fast_buf)}, twist={len(self._twist_odom_buf)})')

    def _write_run_meta(self, collection: str, outcome: str):
        meta_file = self._batch_dir / 'run.json'
        meta = {}
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text())
            except json.JSONDecodeError:
                self.get_logger().warn(f'{meta_file} ilegivel recriando')

        meta.setdefault('created', datetime.now().isoformat(timespec='seconds'))
        meta.setdefault('params', _MPPI_PARAMS)
        meta['goal'] = (None if self._goal_pose is None
                        else [round(float(v), 4) for v in self._goal_pose])
        meta.setdefault('collections', [])

        poses = np.array(self._pose_buf, dtype=np.float64)
        finite = poses[np.isfinite(poses).all(axis=1)] if poses.size else poses
        length = (float(np.hypot(np.diff(finite[:, 0]), np.diff(finite[:, 1])).sum())
                  if len(finite) > 1 else 0.0)
        dist_goal = (float(np.hypot(*(finite[-1, :2] - self._goal_pose[:2])))
                     if len(finite) and self._goal_pose is not None else None)

        entry = {
            'id': collection,
            'seed': int(str(collection).lstrip('c') or 0),
            'outcome': outcome,
            'ticks': len(self._ts_buf),
            'duration_s': round(float(self._ts_buf[-1]), 2),
            'path_length_m': round(length, 3),
            'dist_to_goal_m': None if dist_goal is None else round(dist_goal, 3),
            'start_pose': ([round(float(v), 4) for v in finite[0]]
                           if len(finite) else None),
            'final_pose': ([round(float(v), 4) for v in finite[-1]]
                           if len(finite) else None),
            'saved_at': datetime.now().isoformat(timespec='seconds'),
        }
        meta['collections'] = [c for c in meta['collections'] if c.get('id') != collection]
        meta['collections'].append(entry)
        meta['collections'].sort(key=lambda c: int(str(c['id']).lstrip('c') or 0))

        meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False))


    @staticmethod
    def _to_map(pose_odom: np.ndarray, tf_map_odom: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(tf_map_odom)):
            return pose_odom
        tx, ty, yaw = tf_map_odom
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([tx + c * pose_odom[0] - s * pose_odom[1],
                         ty + s * pose_odom[0] + c * pose_odom[1],
                         pose_odom[2] + yaw])

    def _lookup_map_odom(self) -> np.ndarray:
        try:
            tf = self.tf_buffer.lookup_transform('map', 'odom', rclpy.time.Time())
        except Exception as e:
            self.get_logger().warn(f'TF map<-odom indisponivel: {e}', throttle_duration_sec=5.0)
            return np.full(3, np.nan)
        t = tf.transform.translation
        return np.array([t.x, t.y, self._quat_to_yaw(tf.transform.rotation)])

    def _quat_to_yaw(self, q) -> float:
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        return yaw

    def _path_to_array(self, msg: NavPath) -> np.ndarray:
        pts = [[ps.pose.position.x, ps.pose.position.y] for ps in msg.poses]
        return np.array(pts, dtype=np.float64) if pts else np.empty((0, 2))


def main(args=None):
    rclpy.init(args=args)
    node = AnalysisCollectorNode()

    def _on_term(signum, _frame):
        node.get_logger().info(f'Sinal {signum} recebido encerrando coleta')
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_term)

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        node.finalize('interrupted')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

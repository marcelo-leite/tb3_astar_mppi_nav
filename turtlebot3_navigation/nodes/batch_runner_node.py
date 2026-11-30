#!/usr/bin/env python3
import os
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path as FsPath

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist
from std_msgs.msg import String
from std_srvs.srv import Empty

_LOG_DIR = FsPath(__file__).resolve().parents[1] / 'navigation' / 'raw' / 'nav_logs'
_STACK_LAUNCH = ('turtlebot3_navigation', 'navigation_with_rviz.launch.py')


class BatchRunnerNode(Node):

    def __init__(self):
        super().__init__('batch_runner_node')

        self.declare_parameter('log_root', str(_LOG_DIR))
        self.declare_parameter('batch', '')
        self.declare_parameter('collection', 0)
        self.declare_parameter('collections', 10)
        self.declare_parameter('skip_existing', True)
        self.declare_parameter('goal_x', 2.55)
        self.declare_parameter('goal_y', 2.55)
        self.declare_parameter('goal_yaw', 0.0)
        self.declare_parameter('mppi_viz_enabled', False)
        self.declare_parameter('timeout', 900.0)
        self.declare_parameter('settle', 5.0)
        self.declare_parameter('save_grace', 3.0)
        self.declare_parameter('gazebo_timeout', 120.0)
        self.declare_parameter('reset_service', '/reset_world')

        self._log_root   = FsPath(str(self._p('log_root')))
        batch            = str(self._p('batch')).strip()
        self._batch      = batch or f'run_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        self._batch_dir  = self._log_root / self._batch
        self._single     = int(self._p('collection'))
        self._total      = int(self._p('collections'))
        self._skip       = bool(self._p('skip_existing'))
        self._goal       = (float(self._p('goal_x')),
                            float(self._p('goal_y')),
                            float(self._p('goal_yaw')))
        self._viz        = bool(self._p('mppi_viz_enabled'))
        self._timeout    = float(self._p('timeout'))
        self._settle     = float(self._p('settle'))
        self._grace      = float(self._p('save_grace'))
        self._gz_timeout = float(self._p('gazebo_timeout'))
        self._reset_name = str(self._p('reset_service'))

        self._proc   = None
        self._status = None

        self.create_subscription(String, '/analysis/status', self._status_cb, 10)
        self._pub_cmd  = self.create_publisher(Twist, '/cmd_vel', 10)
        self._reset_cli = self.create_client(Empty, self._reset_name)

    def _p(self, name):
        return self.get_parameter(name).value

    def _status_cb(self, msg: String):
        self._status = msg.data


    def run(self) -> int:
        if not self._wait_gazebo():
            return 1

        targets = self._targets()
        if not targets:
            self.get_logger().info(
                f'Lote {self._batch} ja tem as {self._total} coletas — nada a fazer')
            return 0

        self.get_logger().info(
            f'Lote {self._batch}: coletas {targets} '
            f'(goal={self._goal}, timeout={self._timeout:.0f}s por coleta)')

        results = []
        for i, k in enumerate(targets, 1):
            self.get_logger().info(f'━━ coleta c{k} ({i}/{len(targets)}) ━━')
            results.append((k, self._run_collection(k)))

        done = [k for k, ok in results if ok]
        fail = [k for k, ok in results if not ok]
        self.get_logger().info(
            f'Lote {self._batch} concluido — salvas: {done or "nenhuma"}; '
            f'sem session.npz: {fail or "nenhuma"}')
        return 0 if not fail else 2

    def _wait_gazebo(self) -> bool:
        self.get_logger().info('Aguardando o Gazebo...')
        if not self._reset_cli.wait_for_service(timeout_sec=self._gz_timeout):
            self.get_logger().error(
                f'Servico {self._reset_name} indisponivel — o Gazebo subiu?')
            return False
        t0 = time.monotonic()
        while self.count_publishers('/odom') == 0:
            if time.monotonic() - t0 > self._gz_timeout:
                self.get_logger().error(
                    'Sem publicador em /odom — o robo foi spawnado?')
                return False
            self._wait(1.0)
        self.get_logger().info('Gazebo pronto')
        return True

    def _targets(self) -> list:
        if self._single > 0:
            return [self._single]
        return [k for k in range(1, self._total + 1)
                if not (self._skip and self._session_file(k).is_file())]

    def _session_file(self, k: int) -> FsPath:
        return self._batch_dir / f'c{k}' / 'session.npz'

    def _run_collection(self, k: int) -> bool:
        self._stop_robot()
        if not self._reset_world():
            return False
        self._wait(self._settle)

        self._status = None
        self._proc = self._spawn_stack(k)
        saved = self._wait_session(k)
        self._shutdown_stack()
        self._stop_robot()

        ok = self._session_file(k).is_file()
        self.get_logger().info(
            f'c{k}: {"salva" if ok else "sem session.npz"}'
            f'{"" if saved else " (timeout ou stack encerrado antes do goal)"}')
        return ok


    def _spawn_stack(self, k: int) -> subprocess.Popen:
        cmd = [
            'ros2', 'launch', *_STACK_LAUNCH,
            f'batch:={self._batch}',
            f'collection:={k}',
            'auto_goal:=true',
            f'goal_x:={self._goal[0]}',
            f'goal_y:={self._goal[1]}',
            f'goal_yaw:={self._goal[2]}',
            'rviz:=false',
            f'mppi_viz_enabled:={"true" if self._viz else "false"}',
        ]
        self.get_logger().info('  ' + ' '.join(cmd))
        return subprocess.Popen(cmd, start_new_session=True)

    def _wait_session(self, k: int) -> bool:
        session = self._session_file(k)
        fast    = session.parent / 'highrate.npz'
        t0      = time.monotonic()
        while True:
            rclpy.spin_once(self, timeout_sec=0.2)

            if session.is_file() and fast.is_file():
                self.get_logger().info(f'  c{k} salva (status={self._status})')
                self._wait(self._grace)
                return True

            if self._proc.poll() is not None:
                self.get_logger().warn(
                    f'  stack encerrou sozinho (rc={self._proc.returncode})')
                return False

            elapsed = time.monotonic() - t0
            if elapsed > self._timeout:
                self.get_logger().warn(
                    f'  timeout de {self._timeout:.0f}s — encerrando o stack')
                return False

    def _shutdown_stack(self):
        proc = self._proc
        self._proc = None
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.send_signal(signal.SIGINT)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=60.0)
            return
        except subprocess.TimeoutExpired:
            self.get_logger().warn('  stack nao respondeu ao SIGINT')
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15.0)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            self.get_logger().warn('  stack nao respondeu ao SIGTERM')
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=10.0)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass


    def _reset_world(self) -> bool:
        future = self._reset_cli.call_async(Empty.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec=15.0)
        if not future.done():
            self.get_logger().error(f'  {self._reset_name} nao respondeu')
            return False
        self.get_logger().info(f'  {self._reset_name} ok')
        return True

    def _stop_robot(self):
        for _ in range(5):
            self._pub_cmd.publish(Twist())
            time.sleep(0.1)

    def _wait(self, seconds: float):
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            rclpy.spin_once(self, timeout_sec=0.1)


def main(args=None):
    rclpy.init(args=args)
    node = BatchRunnerNode()
    rc = 1
    try:
        rc = node.run()
    except KeyboardInterrupt:
        node.get_logger().info('Interrompido — encerrando o stack em execucao')
        node._shutdown_stack()
        node._stop_robot()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return rc


if __name__ == '__main__':
    main()

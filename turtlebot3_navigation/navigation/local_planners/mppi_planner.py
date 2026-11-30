import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.signal import savgol_coeffs

from turtlebot3_navigation.navigation.core.pose2d import Pose2D
from turtlebot3_navigation.navigation.core.path import Path
from turtlebot3_navigation.navigation.core.twist import Twist
from turtlebot3_navigation.navigation.tools.reference import extract_reference
from turtlebot3_navigation.navigation.local_planners.local_planner_interface import (
    LocalPlannerInterface,
)

_MAX_V =  0.22   # m/s
_MIN_V = 0.0  # m/s
_MAX_W =  2.84   # rad/s 

# Horizonte de predição
_N  = 60    # passos
_DT = 0.1  # s/passo  →  4 s total

# Amostragem MPPI
_N_SAMPLES = 1000   # trajetórias por ciclo
_LAMBDA    = 1     # temperatura (menor → mais seletivo)
_GAMMA     = 0.0  # peso do custo de controle (0 → desligado; γ/λ = 0,05)
_SIGMA_V   = 0.05  # desvio-padrão da perturbação em v
_SIGMA_W   = 0.4  # desvio-padrão da perturbação em w
_ALPHA     = 0.01   # fração de amostras exploratórias (ruído puro, v = ε)

# Ganhos dos critérios de custo
# https://github.com/ros-planning/navigation2/blob/humble/nav2_mppi_controller/src/critics/path_align_critic.cpp
_Q_R    = 20  # alinhamento ao caminho (média L2)
# https://github.com/ros-planning/navigation2/blob/humble/nav2_mppi_controller/src/critics/path_follow_critic.cpp
_Q_TERM = 5   # distância do último ponto ao lookahead
# https://github.com/ros-planning/navigation2/blob/humble/nav2_mppi_controller/src/critics/path_angle_critic.cpp
_Q_HEAD            = 8  # alinhamento de heading (ativado por gating)
_PA_MAX_ANGLE      = 1.2   # rad — limiar de ativação do critério de heading
_PA_DISTANCE       = 0.1   # m — distância do ponto de mira do critério de heading
_PA_FWD_PREFERENCE = True  # preferência por movimento à frente

# https://github.com/ros-planning/navigation2/blob/humble/nav2_mppi_controller/src/critics/obstacles_critic.cpp
# https://github.com/ros-navigation/navigation2/blob/humble/nav2_mppi_controller/src/critics/constraint_critic.cpp
_Q_CONSTRAINT = 4.0
# https://github.com/ros-navigation/navigation2/blob/humble/nav2_mppi_controller/src/critics/prefer_forward_critic.cpp
_Q_FORWARD = 30.0
# https://github.com/ros-navigation/navigation2/blob/humble/nav2_mppi_controller/src/critics/twirling_critic.cpp
_Q_TWIRL = 10.0

_Q_SPEED = 300.0
# _V_DES   = _MAX_V
_V_DES = 0.15

_Q_OBS     = 20.0
_D_OBS_MAX = 0.8 * _MAX_V * _N * _DT
_OBS_CELL  = 0.01
_COLLISION_COST = 10000
_NEAR_GOAL_DIST = 0.5
_ROBOT_RADIUS   = 0.1


_SGF_WINDOW = 5   
_SGF_ORDER  = 2   

_BETA_DECAY = 1

_REF_LOOKAHEAD = 0.0
_REF_SEARCH    = 1.0

_GOAL_TOL = 0.15  # m


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class MPPIPlanner(LocalPlannerInterface):

    TUNABLE = (
        "q_r", "q_term", "q_head", "q_obs", "q_constraint", "q_forward", "q_twirl",
        "q_speed", "v_des",
        "d_obs_max", "collision_cost", "near_goal_distance",
        "lamda", "gamma", "n_samples", "sigma_v", "sigma_w", "alpha",
        "pa_max_angle", "pa_fwd_preference", "pa_distance",
        "ref_lookahead", "ref_search",
        "sgf_window", "sgf_order", "beta_decay",
    )

    MODEL = (
        "goal_tolerance", "min_linear_velocity",
        "max_linear_velocity", "max_angular_velocity",
        "n_steps", "dt", "seed", "obs_cell", "robot_radius",
    )

    PARAMS = TUNABLE + MODEL

    def __init__(self, weights: dict | None = None, params: dict | None = None):
        self.goal_tolerance       = _GOAL_TOL
        self.min_linear_velocity  = _MIN_V
        self.max_linear_velocity  = _MAX_V
        self.max_angular_velocity = _MAX_W
        self.n_steps = _N
        self.dt      = _DT
        self.seed    = 0
        self.obs_cell = _OBS_CELL
        self.robot_radius = _ROBOT_RADIUS

        self.q_r       = _Q_R
        self.q_term    = _Q_TERM
        self.q_head    = _Q_HEAD
        self.q_obs     = _Q_OBS
        self.q_constraint = _Q_CONSTRAINT
        self.q_forward = _Q_FORWARD
        self.q_twirl = _Q_TWIRL
        self.q_speed = _Q_SPEED
        self.v_des   = _V_DES
        self.d_obs_max = _D_OBS_MAX
        self.collision_cost     = _COLLISION_COST
        self.near_goal_distance = _NEAR_GOAL_DIST
        self.lamda       = float(_LAMBDA)
        self.gamma       = float(_GAMMA)
        self.n_samples = _N_SAMPLES
        self.sigma_v   = _SIGMA_V
        self.sigma_w   = _SIGMA_W
        self.alpha     = _ALPHA
        self.pa_max_angle      = _PA_MAX_ANGLE
        self.pa_distance       = _PA_DISTANCE
        self.pa_fwd_preference = _PA_FWD_PREFERENCE
        self.ref_lookahead     = _REF_LOOKAHEAD
        self.ref_search        = _REF_SEARCH
        self.sgf_window = _SGF_WINDOW
        self.sgf_order  = _SGF_ORDER
        self.beta_decay = _BETA_DECAY
        if weights:
            self.set_weights(weights)
        if params:
            self.set_params(params)

        self.prev_v: float = 0.0
        self.prev_w: float = 0.0

        self._prev_v_traj: np.ndarray | None = None
        self._prev_w_traj: np.ndarray | None = None
        self._hist_v: list[float] = []
        self._hist_w: list[float] = []

        self._obs_points: np.ndarray | None = None
        self._obs_field: tuple | None = None
        self._nn_buf: tuple | None = None

        self._in_rotation: bool = False
        self._near_goal: bool = False
        self._ref_s: float = 0.0

        self._rng = np.random.default_rng(self.seed)

    @property
    def reversing_allowed(self) -> bool:
        return self.min_linear_velocity < 0.0

    def get_params(self) -> dict:
        return {k: getattr(self, k) for k in self.PARAMS}

    def set_params(self, params: dict) -> None:
        for k, v in params.items():
            if k not in self.PARAMS:
                raise KeyError(f"'{k}' não é um parâmetro do MPPIPlanner "
                               f"(válidos: {self.PARAMS})")
            setattr(self, k, v)
        if "seed" in params:
            self._rng = np.random.default_rng(self.seed)

    def set_weights(self, weights: dict) -> None:
        for k, v in weights.items():
            if k not in self.TUNABLE:
                raise KeyError(f"'{k}' não é um parâmetro ajustável do MPPIPlanner "
                               f"(válidos: {self.TUNABLE})")
            setattr(self, k, v)

    def set_path(self, path: Path, current_pose=None) -> None:
        self._ref_s = 0.0

    def reset(self) -> None:
        self.prev_v = 0.0
        self.prev_w = 0.0
        self._prev_v_traj = None
        self._prev_w_traj = None
        self._hist_v = []
        self._hist_w = []
        self._in_rotation = False
        self._ref_s = 0.0

    def set_obstacles(self, points) -> None:
        if points is None or len(points) == 0:
            self._obs_points = None
            self._obs_field  = None
            return
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            self._obs_points = None
            self._obs_field  = None
            return
        self._obs_points = pts
        self._obs_field  = self._build_obstacle_field(pts)

    def _build_obstacle_field(self, pts: np.ndarray) -> tuple:
        cell = float(self.obs_cell)
        pad  = self.d_obs_max + self.robot_radius + 2.0 * cell
        x0   = float(pts[:, 0].min()) - pad
        y0   = float(pts[:, 1].min()) - pad
        nx   = int((float(pts[:, 0].max()) + pad - x0) / cell) + 1
        ny   = int((float(pts[:, 1].max()) + pad - y0) / cell) + 1

        free = np.ones((ny, nx), dtype=bool)
        ix = np.clip(((pts[:, 0] - x0) / cell).astype(np.int32), 0, nx - 1)
        iy = np.clip(((pts[:, 1] - y0) / cell).astype(np.int32), 0, ny - 1)
        free[iy, ix] = False

        field = distance_transform_edt(free, sampling=cell) - self.robot_radius
        np.clip(field, -self.robot_radius, self.d_obs_max, out=field)
        return field.astype(np.float32), x0, y0, nx, ny, cell

    def _nearest_ref_dist(self, tx: np.ndarray, ty: np.ndarray,
                          ref_xy: np.ndarray) -> np.ndarray:
        n = tx.size
        if self._nn_buf is None or self._nn_buf[0].size != n:
            self._nn_buf = tuple(np.empty(n, dtype=np.float32) for _ in range(3))
        best, acc, tmp = self._nn_buf
        best.fill(np.inf)
        for rx, ry in ref_xy:
            np.subtract(tx, rx, out=tmp)
            np.multiply(tmp, tmp, out=acc)
            np.subtract(ty, ry, out=tmp)
            np.multiply(tmp, tmp, out=tmp)
            np.add(acc, tmp, out=acc)
            np.minimum(best, acc, out=best)
        return np.sqrt(best)

    def _obstacle_dist(self, tx: np.ndarray, ty: np.ndarray) -> np.ndarray:
        field, x0, y0, nx, ny, cell = self._obs_field
        jx = np.clip(((tx - x0) / cell).astype(np.int32), 0, nx - 1)
        jy = np.clip(((ty - y0) / cell).astype(np.int32), 0, ny - 1)
        return field[jy, jx]

    def compute_velocity(self, current_pose: Pose2D, path: Path):
        if path is None or path.is_empty():
            return Twist(), None

        if path.get_distance_to_goal(current_pose) < self.goal_tolerance:
            self.prev_v = 0.0
            self.prev_w = 0.0
            self._prev_v_traj = None
            self._prev_w_traj = None
            self._hist_v = []
            self._hist_w = []
            self._in_rotation = False
            return Twist(), None

        self._near_goal = (path.get_distance_to_goal(current_pose)
                           < self.near_goal_distance)

        ref_xy, path_heading = self._extract_reference(current_pose, path)

        herr = math.atan2(math.sin(current_pose.theta - path_heading),
                          math.cos(current_pose.theta - path_heading))

        v_cmd, w_cmd, best_v_traj, best_w_traj, debug = self._optimize(
            current_pose, ref_xy, herr
        )

        self.prev_v = v_cmd
        self.prev_w = w_cmd
        self._prev_v_traj = best_v_traj
        self._prev_w_traj = best_w_traj
        self._hist_v = (self._hist_v + [v_cmd])[-16:]
        self._hist_w = (self._hist_w + [w_cmd])[-16:]

        twist = Twist()
        twist.linear.x  = float(np.clip(v_cmd, self.min_linear_velocity,
                                        self.max_linear_velocity))
        twist.angular.z = float(np.clip(w_cmd, -self.max_angular_velocity,
                                        self.max_angular_velocity))
        return twist, debug

    def _optimize(
        self,
        pose: Pose2D,
        ref_xy: np.ndarray,
        herr: float,
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        N     = self.n_steps
        max_v = self.max_linear_velocity
        min_v = self.min_linear_velocity
        max_w = self.max_angular_velocity

        if self._prev_v_traj is not None:
            warm_v = np.empty(N)
            warm_w = np.empty(N)
            warm_v[:-1] = self._prev_v_traj[1:]
            warm_v[-1]  = warm_v[-2]
            warm_w[:-1] = self._prev_w_traj[1:]
            warm_w[-1]  = 0.0
        else:
            warm_v = np.full(N, 0)
            warm_w = np.full(N,0)


        K = self.n_samples
        eps_v = self._rng.normal(0.0, self.sigma_v, size=(K, N))
        eps_w = self._rng.normal(0.0, self.sigma_w, size=(K, N))

        v_traj = eps_v    # (K, N)
        w_traj = eps_w    # (K, N)

        n_nominal = K - int(round(np.clip(self.alpha, 0.0, 1.0) * K))
        if n_nominal > 0:
            v_traj[0] = 0.0
            w_traj[0] = 0.0
        v_traj[:n_nominal] += warm_v
        w_traj[:n_nominal] += warm_w



        if self.pa_distance > 0.0:
            step   = self.v_des * self.dt
            pa_idx = int(round(self.pa_distance / step)) - 1
            pa_idx = min(max(pa_idx, 0), ref_xy.shape[0] - 1)
        else:
            pa_idx = ref_xy.shape[0] - 1

        gx, gy = float(ref_xy[pa_idx, 0]), float(ref_xy[pa_idx, 1])
        pose_angle = self._pose_point_angle(pose.x, pose.y, pose.theta,
                                            gx, gy, self.pa_fwd_preference)
        apply_heading = pose_angle >= self.pa_max_angle

        costs = self._batch_cost(v_traj, w_traj, pose.x, pose.y, pose.theta,
                                 ref_xy, gx, gy, apply_heading)

        # escalonamento do custo do controle
        # γ Σₖ ûₖᵀ Σ⁻¹ (vₖⁱ − ûₖ)
        if self.gamma > 0.0:
            u_hat = np.stack([warm_v, warm_w], axis=-1)[..., None]   # u_k   (N, 2, 1)
            v     = np.stack([v_traj, w_traj], axis=-1)[..., None]   # v_k  (K, N, 2, 1)
            Sigma = np.diag([self.sigma_v ** 2, self.sigma_w ** 2])  # Σ - Matriz de covariância    (2, 2)
            Sigma_inv = np.linalg.inv(Sigma)                          # Σ⁻¹ - Matriz inversa da covariância
            u_hat_T   = u_hat.swapaxes(-1, -2)                        # U_k transposta  (N, 1, 2)
            ctrl = u_hat_T @ Sigma_inv @ (v - u_hat)                  # 
            costs = costs + self.gamma * ctrl.sum(axis=(1, 2, 3))     #

        beta    = float(np.min(costs))
        weights = np.exp(-(costs - beta) / self.lamda)
        weights /= (weights.sum() + 1e-12)

  
        # MPPI-Generic
        best_v_traj = np.clip(self._apply_sgf(weights @ v_traj, self._hist_v), min_v, max_v)
        best_w_traj = np.clip(self._apply_sgf(weights @ w_traj, self._hist_w), -max_w, max_w)

        best_v = float(best_v_traj[0])
        best_w = float(best_w_traj[0])

        debug = {
            'v_traj':      v_traj,
            'w_traj':      w_traj,
            'weights':     weights,
            'costs':       costs,
            'best_v_traj': best_v_traj,
            'best_w_traj': best_w_traj,
            'ref_xy':      ref_xy,
            'warm_v':      warm_v,
            'warm_w':      warm_w,
            'n_nominal':   n_nominal,
        }
        return best_v, best_w, best_v_traj, best_w_traj, debug

    def _apply_sgf(self, seq: np.ndarray, hist: list[float]) -> np.ndarray:
        w = int(self.sgf_window)
        o = int(self.sgf_order)
        if o < 1 or w < 3 or w % 2 == 0 or w > seq.shape[0] or o >= w:
            return seq
        h    = (w - 1) // 2
        past = np.zeros(h)
        tail = np.asarray(hist[-h:], dtype=float)
        if tail.size:
            past[-tail.size:] = tail
        buf = np.concatenate([past, seq, np.full(h, seq[-1])])
        return np.convolve(buf, savgol_coeffs(w, o), mode="valid")

    def _batch_cost(
        self,
        v_traj: np.ndarray,
        w_traj: np.ndarray,
        x0: float,
        y0: float,
        th0: float,
        ref_xy: np.ndarray,
        gx: float,
        gy: float,
        apply_heading: bool,
    ) -> np.ndarray:
        K  = v_traj.shape[0]
        N  = v_traj.shape[1]
        dt = self.dt

        # rollout unicycle vetorizado
        cum_w   = np.cumsum(w_traj, axis=1) * dt           # (K, N)
        th_post = th0 + cum_w                               # heading após w[k]
        th_pre  = th_post - w_traj * dt
        cos_th  = np.cos(th_pre)
        sin_th  = np.sin(th_pre)
        traj_x  = x0 + np.cumsum(v_traj * cos_th, axis=1) * dt    # (K, N)
        traj_y  = y0 + np.cumsum(v_traj * sin_th, axis=1) * dt    # (K, N)

        flat_x = traj_x.reshape(-1).astype(np.float32)
        flat_y = traj_y.reshape(-1).astype(np.float32)

        align_d = self._nearest_ref_dist(flat_x, flat_y,
                                         np.asarray(ref_xy, dtype=np.float32))

        q_run = np.zeros(K)

        q_run += self.q_r * np.mean(align_d.reshape(K, N), axis=1)   # alinhamento ao caminho

        if apply_heading and self.q_head:             # heading (gating por pa_max_angle)
            yaws_between = np.arctan2(gy - traj_y, gx - traj_x)   # (K, N)
            yaws = np.abs(_wrap(yaws_between - th_post))
            if self.reversing_allowed and not self.pa_fwd_preference:
                corr_pts = np.where(yaws < np.pi / 2.0,
                                    yaws_between, _wrap(yaws_between + np.pi))
                yaws = np.abs(_wrap(corr_pts - th_post))
            q_run += self.q_head * np.mean(yaws, axis=1)

        over  = np.maximum(0.0, v_traj - self.max_linear_velocity)
        under = np.maximum(0.0, self.min_linear_velocity - v_traj)
        q_run += self.q_constraint * ((over + under) * dt).sum(axis=1)

        if not self._near_goal:
            q_run += self.q_forward * (np.maximum(-v_traj, 0.0) * dt).sum(axis=1)
            q_run += self.q_twirl * np.mean(np.abs(w_traj), axis=1)
            q_run += self.q_speed * np.mean((v_traj - self.v_des) ** 2, axis=1)

        if self._obs_field is not None:                           # repulsão de obstáculos
            clear = self._obstacle_dist(flat_x, flat_y).reshape(K, N)

            if self._near_goal:
                pen = 0.0
            else:
                repulsive = np.maximum(0.0, self.d_obs_max - clear)
                decay = self.beta_decay ** np.arange(N)           # (N,)
                pen = self.q_obs * (repulsive @ decay) / decay.sum()

            q_run += np.where((clear <= 0.0).any(axis=1), self.collision_cost, pen)

 
        d_term   = np.hypot(traj_x[:, -1] - ref_xy[-1, 0],
                            traj_y[:, -1] - ref_xy[-1, 1])
        phi_term = self.q_term * d_term

        return q_run + phi_term

    @staticmethod
    def _pose_point_angle(px, py, pyaw, gx, gy, fwd_pref) -> float:
        yaw = math.atan2(gy - py, gx - px)
        if not fwd_pref:
            return min(abs(_wrap(yaw - pyaw)),
                       abs(_wrap(yaw - _wrap(pyaw + math.pi))))
        return abs(_wrap(yaw - pyaw))

    def _extract_reference(self, pose: Pose2D, path: Path) -> tuple[np.ndarray, float]:
        ref_xy, heading, self._ref_s = extract_reference(
            pose, path,
            n_steps=self.n_steps,
            step=self.v_des * self.dt,
            lookahead=self.ref_lookahead,
            search=self.ref_search,
            s_prev=self._ref_s,
        )
        return ref_xy, heading



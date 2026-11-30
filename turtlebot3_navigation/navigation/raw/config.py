import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[3]))  # src/turtlebot3_navigation/

DATA_DIR = Path(__file__).parent / 'path'

EPSILON_PROD = 0.05
SMOOTH_ITER = 4

BSPLINE_TOL = 0.008
BSPLINE_DEG = 3
BSPLINE_N = None

PRUNE_EPS = 0.008
CTRL_STEP = 0.05
SMOOTH_SIGMA = 0.01
OUT_STEP = 0.10

plt_style = {'figure.dpi': 120, 'font.size': 10}


def load_paths() -> dict:
    npy_files = sorted(DATA_DIR.glob('*.npy'))
    return {f.stem: np.load(f) for f in npy_files}


def path_length(xy: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))


def resample(xy: np.ndarray, step: float = CTRL_STEP) -> np.ndarray:
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    if s[-1] <= 0.0:
        return xy
    u = np.append(np.arange(0.0, s[-1], step), s[-1])
    return np.column_stack([np.interp(u, s, xy[:, 0]), np.interp(u, s, xy[:, 1])])


def prune_smooth(xy: np.ndarray, eps: float = PRUNE_EPS, sigma: float = SMOOTH_SIGMA,
                 step_out: float = OUT_STEP, degree: int = BSPLINE_DEG) -> tuple:
    from turtlebot3_navigation.navigation.tools.rdp import rdp
    from turtlebot3_navigation.navigation.tools.bspline import bspline

    pruned = rdp(xy, eps)
    ctrl = resample(pruned, CTRL_STEP)
    n_out = max(int(round(path_length(xy) / step_out)) + 1, 4)
    return pruned, bspline(ctrl, sigma, degree, n_out=n_out)

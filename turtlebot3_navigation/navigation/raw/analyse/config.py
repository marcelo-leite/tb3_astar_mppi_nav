import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[5]))

N_PANELS = 6
_LOGS_DIR = Path(__file__).parent.parent / 'nav_logs'

SESSION = 'maze'
COLLECTION = 1

ROBOT_RADIUS = 0.1


def _collections(batch: Path) -> list[Path]:
    cs = [d for d in batch.glob('c*')
          if d.is_dir() and d.name[1:].isdigit() and (d / 'session.npz').is_file()]
    return sorted(cs, key=lambda d: int(d.name[1:]))


def _default_session() -> Path:
    name = os.environ.get('MPPI_SESSION', SESSION)
    if not name:
        return _latest_session()
    p = Path(name).expanduser()
    if not p.is_absolute():
        p = _LOGS_DIR / p
    return p


def _default_collection() -> int:
    return int(os.environ.get('MPPI_COLLECTION', COLLECTION))


def _latest_session() -> Path:
    batches = [d for d in _LOGS_DIR.glob('*') if d.is_dir() and _collections(d)]
    dirs    = [d for d in _LOGS_DIR.glob('*') if (d / 'session.npz').is_file()]
    files   = list(_LOGS_DIR.glob('*.npz'))
    latest = max(batches + dirs + files, key=lambda p: p.stat().st_mtime, default=None)
    return latest


def resolve_collection(path=None, collection=None) -> Path:
    p = Path(path) if path is not None else _default_session()
    k = _default_collection() if collection is None else collection
    if p.is_dir() and not (p / 'session.npz').is_file():
        cs = _collections(p)
        match = [c for c in cs if c.name == f'c{k}']
        return match[0] if match else cs[0]
    return p


def collections(path=None) -> list[Path]:
    p = Path(path) if path is not None else _default_session()
    if p.is_dir() and not (p / 'session.npz').is_file():
        cs = _collections(p)
        return cs
    return [p]


def session_file(path=None, name='session.npz') -> Path:
    p = resolve_collection(path)
    if p.is_dir():
        return p / name
    return p


def load_session(path=None) -> dict:
    f = session_file(path)
    print(f'Loading: {f}')
    return dict(np.load(f, allow_pickle=True))


def load_highrate(path=None) -> dict | None:
    f = session_file(path, 'highrate.npz')
    if f.name != 'highrate.npz' or not f.is_file():
        return None
    print(f'Loading: {f}')
    return dict(np.load(f, allow_pickle=True))


def cells_extent(H, W, resolution, origin_xy):
    xmin, ymin = float(origin_xy[0]), float(origin_xy[1])
    return [xmin, xmin + W * resolution, ymin, ymin + H * resolution]


def rollout(x0: float, y0: float, th0: float,
            v_traj: np.ndarray, w_traj: np.ndarray, dt: float) -> np.ndarray:
    S, N = v_traj.shape
    x  = np.full(S, x0, dtype=np.float64)
    y  = np.full(S, y0, dtype=np.float64)
    th = np.full(S, th0, dtype=np.float64)
    xy = np.empty((S, N, 2), dtype=np.float64)
    for k in range(N):
        x  = x  + v_traj[:, k] * np.cos(th) * dt
        y  = y  + v_traj[:, k] * np.sin(th) * dt
        th = th + w_traj[:, k] * dt
        xy[:, k, 0] = x
        xy[:, k, 1] = y
    return xy


plt_style = {'figure.dpi': 130, 'font.size': 9}

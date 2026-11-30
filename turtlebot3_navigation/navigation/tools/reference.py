import math
import numpy as np


def _as_xy(path) -> np.ndarray:
    pts = getattr(path, 'waypoints', path)
    if len(pts) and hasattr(pts[0], 'x'):
        return np.array([[p.x, p.y] for p in pts], dtype=np.float64).reshape(-1, 2)
    return np.asarray(pts, dtype=np.float64).reshape(-1, 2)


def _as_point(pose) -> tuple[float, float]:
    if hasattr(pose, 'x'):
        return float(pose.x), float(pose.y)
    return float(pose[0]), float(pose[1])


def path_arc(path) -> tuple[np.ndarray, np.ndarray]:
    xy = _as_xy(path)
    if xy.shape[0] < 2:
        return xy, np.zeros(xy.shape[0])
    keep = np.concatenate((
        [True], np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])) > 1e-9))
    xy = xy[keep]
    if xy.shape[0] < 2:
        return xy, np.zeros(xy.shape[0])
    seg = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    return xy, np.concatenate(([0.0], np.cumsum(seg)))


def project_arc(pose, xy: np.ndarray, cum: np.ndarray,
                s_prev: float | None = None, search: float = 0.0) -> float:
    px, py = _as_point(pose)
    seg  = np.diff(xy, axis=0)
    len2 = np.maximum(np.einsum('ij,ij->i', seg, seg), 1e-12)
    rel  = np.array([px, py]) - xy[:-1]
    t    = np.clip(np.einsum('ij,ij->i', rel, seg) / len2, 0.0, 1.0)
    foot = xy[:-1] + t[:, None] * seg
    dist = np.hypot(foot[:, 0] - px, foot[:, 1] - py)

    if s_prev is not None and search > 0.0:
        near = (cum[1:] >= s_prev - search) & (cum[:-1] <= s_prev + search)
        if near.any():
            dist = np.where(near, dist, np.inf)

    i = int(dist.argmin())
    return float(cum[i] + t[i] * math.sqrt(len2[i]))


def sample_arc(xy: np.ndarray, cum: np.ndarray, s) -> np.ndarray:
    s = np.atleast_1d(np.asarray(s, dtype=np.float64))
    return np.column_stack((np.interp(s, cum, xy[:, 0]),
                            np.interp(s, cum, xy[:, 1])))


def heading_arc(xy: np.ndarray, cum: np.ndarray, s: float, span: float) -> float:
    s1 = min(s + span, float(cum[-1]))
    s0 = max(s1 - span, 0.0)
    p  = sample_arc(xy, cum, [s0, s1])
    dx, dy = p[1, 0] - p[0, 0], p[1, 1] - p[0, 1]
    if dx * dx + dy * dy < 1e-12:
        return math.atan2(xy[-1, 1] - p[0, 1], xy[-1, 0] - p[0, 0])
    return math.atan2(dy, dx)


def extract_reference(pose, path, n_steps: int, step: float,
                      lookahead: float = 0.0, search: float = 0.0,
                      s_prev: float | None = None
                      ) -> tuple[np.ndarray, float, float]:
    xy, cum = path_arc(path)

    if xy.shape[0] < 2:
        px, py = _as_point(pose)
        end = xy[0] if xy.shape[0] else np.array([px, py])
        return (np.repeat(end[None, :], n_steps, axis=0),
                math.atan2(end[1] - py, end[0] - px), 0.0)

    s = project_arc(pose, xy, cum, s_prev, search)
    arc = s + lookahead + step * np.arange(1, n_steps + 1)
    return (sample_arc(xy, cum, np.minimum(arc, cum[-1])),
            heading_arc(xy, cum, s, max(lookahead, step)),
            s)


if __name__ == '__main__':
    reta_a = np.array([[0.0, 0.0], [4.0, 0.0]])
    reta_b = np.array([[4.0, 0.0], [4.0, 4.0]])
    caminho = np.vstack((reta_a, reta_b))

    xy, cum = path_arc(caminho)
    print(f'polilinha: {len(caminho)} pontos, {cum[-1]:.2f} m de arco')

    N, STEP = 30, 0.022
    print(f'janela: {N} pontos a cada {STEP} m = {N * STEP:.2f} m\n')

    ref, head, s = extract_reference((3.95, 0.05, 0.0), caminho, N, STEP, search=1.0)
    print(caminho)
    # print(ref)

import numpy as np


def _perp_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    if np.all(a == b):
        return float(np.linalg.norm(pt - a))
    return float(np.abs(np.cross(b - a, a - pt)) / np.linalg.norm(b - a))


def _rdp_recursive(points: list, epsilon: float) -> list:
    if len(points) < 3:
        return points
    start, end = points[0], points[-1]
    dmax, index = 0.0, 0
    for i in range(1, len(points) - 1):
        d = _perp_dist(points[i], start, end)
        if d > dmax:
            dmax, index = d, i
    if dmax > epsilon:
        return (
            _rdp_recursive(points[: index + 1], epsilon)[:-1]
            + _rdp_recursive(points[index:], epsilon)
        )
    return [start, end]


def rdp(xy: np.ndarray, epsilon: float) -> np.ndarray:
    pts = [xy[i] for i in range(len(xy))]
    return np.array(_rdp_recursive(pts, epsilon))

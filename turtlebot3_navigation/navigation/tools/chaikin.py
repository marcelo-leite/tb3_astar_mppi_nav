import numpy as np


def chaikin(xy: np.ndarray, iterations: int = 2) -> np.ndarray:
    if len(xy) < 3:
        return xy
    pts = xy.copy().astype(float)
    for _ in range(iterations):
        new_pts = [pts[0]]
        for i in range(len(pts) - 1):
            q = 0.75 * pts[i] + 0.25 * pts[i + 1]
            r = 0.25 * pts[i] + 0.75 * pts[i + 1]
            new_pts.extend([q, r])
        new_pts.append(pts[-1])
        pts = np.array(new_pts)
    return pts

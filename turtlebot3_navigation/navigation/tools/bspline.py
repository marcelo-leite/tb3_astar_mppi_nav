import numpy as np
from scipy.interpolate import splprep, splev


def bspline(xy: np.ndarray, sigma: float = 0.008, degree: int = 3,
            n_out: int = None) -> np.ndarray:
    pts = np.asarray(xy, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        return pts

    keep = np.concatenate([[True], np.any(np.diff(pts, axis=0) != 0.0, axis=1)])
    uniq = pts[keep]
    k = min(degree, len(uniq) - 1)
    if len(uniq) < 3 or k < 2:
        return pts

    try:
        tck, _ = splprep([uniq[:, 0], uniq[:, 1]], s=len(uniq) * sigma ** 2, k=k)
    except (TypeError, ValueError):
        return pts

    if n_out is None:
        n_out = 4 * len(uniq)

    out = np.column_stack(splev(np.linspace(0, 1, n_out), tck))
    out[0] = uniq[0]
    out[-1] = uniq[-1]
    return out

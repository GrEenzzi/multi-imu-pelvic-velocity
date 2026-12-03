"""Window coverage, overlap averaging and physical segment scores."""
from typing import Any

import numpy as np


def window_starts(interval_count,stride=200,cover_tail=False,length=200):
    if interval_count<length:return []
    starts=list(range(0,interval_count-length+1,stride))
    if cover_tail and starts[-1]!=interval_count-length:starts.append(interval_count-length)
    return starts


def _finite(value: Any, name: str) -> np.ndarray:
    out = np.asarray(value, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return out

def merge_overlapping_predictions(window_starts: Any, prediction: Any,
                                  n_intervals: int, *, require_full_coverage: bool = True
                                  ) -> tuple[np.ndarray, np.ndarray]:
    """Equal-average window velocity predictions at each unique interval.

    Returns [n_intervals,3] velocity and [n_intervals] coverage count. Uncovered
    intervals remain explicit NaN when require_full_coverage=False. Integration
    must not bridge those gaps. Duplicate start indices are forbidden.
    """
    pred = _finite(prediction, "prediction")
    starts_raw = np.asarray(window_starts)
    if starts_raw.ndim != 1 or pred.ndim != 3 or pred.shape[-1] != 3:
        raise ValueError("expected starts[W], prediction[W,T,3]")
    if len(starts_raw) != len(pred) or n_intervals <= 0 or pred.shape[1] == 0:
        raise ValueError("invalid window or segment size")
    if not np.issubdtype(starts_raw.dtype, np.integer):
        raise ValueError("window starts must be integer indices")
    starts = starts_raw.astype(np.int64)
    if len(set(starts.tolist())) != len(starts):
        raise ValueError("duplicate window starts")
    if np.any(starts < 0) or np.any(starts + pred.shape[1] > n_intervals):
        raise ValueError("window crosses segment boundaries")
    sums = np.zeros((n_intervals, 3), dtype=np.float64)
    count = np.zeros(n_intervals, dtype=np.int64)
    for start, value in zip(starts, pred):
        sums[start:start + len(value)] += value
        count[start:start + len(value)] += 1
    if require_full_coverage and np.any(count == 0):
        raise ValueError("uncovered trajectory intervals; tail/short-segment policy required")
    out = np.full_like(sums, np.nan)
    np.divide(sums, count[:, None], out=out, where=count[:, None] > 0)
    return out, count

def trajectory_metrics(velocity: Any, position: Any, dt: Any) -> dict:
    """Integrate unique intervals; align position only, never rotation/scale.

    RMSE uses 3D Euclidean endpoint distance over the T predicted endpoints,
    excluding the trivially aligned initial point. Position is [T+1,3].
    """
    v, p, delta = (_finite(velocity, "velocity"), _finite(position, "position"),
                    _finite(dt, "dt"))
    if v.ndim != 2 or v.shape[-1] != 3 or p.shape != (len(v) + 1, 3):
        raise ValueError("expected velocity[T,3], position[T+1,3]")
    if not len(v) or delta.shape != (len(v),) or np.any(delta <= 0):
        raise ValueError("invalid dt or empty trajectory")
    predicted = np.vstack([p[0], p[0] + np.cumsum(v * delta[:, None], axis=0)])
    error = predicted[1:] - p[1:]
    return {"trajectory_rmse_3d": float(np.sqrt(np.mean(np.sum(error * error, axis=1)))),
            "epe_3d": float(np.linalg.norm(error[-1])),
            "n_predicted_endpoints": len(v), "duration_s": float(delta.sum()),
            "initial_point_in_rmse": False, "predicted_position": predicted}

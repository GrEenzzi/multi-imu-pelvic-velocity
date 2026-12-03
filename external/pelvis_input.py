"""Study-specific adapter from pelvis interval channels to the EqNIO feature input."""
import numpy as np


def inertial_input(pelvis_intervals):
    """Return (time, 6) ordered angular rate and specific force for the upstream O(2) transform."""
    x = np.asarray(pelvis_intervals)
    if x.ndim != 2 or x.shape[1] != 6:
        raise ValueError("Expected six channels from one pelvis IMU")
    if not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all():
        raise ValueError("Supply finite floating-point values for an accepted window")
    channels = np.concatenate((x[:, 3:6], x[:, :3]), axis=1)
    channels[:, 5] += 9.81
    return channels

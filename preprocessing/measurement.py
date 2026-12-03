"""Feature and optical-reference construction for valid, contiguous input arrays."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

NODES = ("pelvis", "thigh_left", "thigh_right", "shank_left", "shank_right", "foot_left", "foot_right")


def quaternion_matrices(q, order):
    q = np.asarray(q, dtype=np.float64)
    if order not in ('wxyz', 'xyzw') or q.ndim != 2 or q.shape[1] != 4:
        raise ValueError('explicit wxyz/xyzw quaternion convention and Nx4 required')
    norm = np.linalg.norm(q, axis=1)
    if not np.isfinite(q).all() or np.any(norm < 1e-10):
        raise ValueError('invalid quaternion')
    q = q / norm[:, None]
    return Rotation.from_quat(q[:, [1, 2, 3, 0]] if order == 'wxyz' else q).as_matrix()

def angular_velocity(q, time, order, direction='sensor_to_common'):
    """Finite rotation-log average, rad/s in the common frame on each interval."""
    time = np.asarray(time, dtype=np.float64)
    dt = np.diff(time)
    if len(time) != len(q) or not np.isfinite(time).all() or np.any(dt <= 0):
        raise ValueError('strictly increasing finite endpoint time required')
    r = quaternion_matrices(q, order)
    if direction == 'common_to_sensor':
        r = r.transpose(0, 2, 1)
    elif direction != 'sensor_to_common':
        raise ValueError('rotation direction not established')
    delta = r[1:] @ r[:-1].transpose(0, 2, 1)
    return Rotation.from_matrix(delta).as_rotvec() / dt[:, None]


def aligned_positions(trial,offset_s):
    """Linear interpolation only within two valid adjacent C3D endpoints."""
    t=np.asarray(trial['time'])+float(offset_s);mt=np.asarray(trial['mocap_time'])
    p=np.asarray(trial['position']);valid=np.asarray(trial['position_valid'],bool)
    hi=np.searchsorted(mt,t,side='right');lo=hi-1
    # Exactly the last endpoint is valid without extrapolation.
    exactlast=np.isclose(t,mt[-1],atol=1e-10,rtol=0)
    lo[exactlast]=len(mt)-2;hi[exactlast]=len(mt)-1
    good=(lo>=0)&(hi<len(mt));indices=np.flatnonzero(good)
    good[indices]&=valid[lo[indices]]&valid[hi[indices]]
    result=np.full((len(t),3),np.nan)
    i=np.flatnonzero(good);weight=(t[i]-mt[lo[i]])/(mt[hi[i]]-mt[lo[i]])
    result[i]=p[lo[i]]*(1-weight[:,None])+p[hi[i]]*weight[:,None]
    return result,good

def rotated_features(x,rotation):
    r=np.asarray(rotation,dtype=np.float64)
    if r.shape!=(3,3) or not np.allclose(r.T@r,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(r),1,atol=1e-5):
        raise ValueError('invalid calibration rotation')
    a=np.asarray(x).reshape(*x.shape[:-1],2,3)
    return np.einsum('ij,...j->...i',r,a).reshape(x.shape).astype('float32')


def segment_arrays(time, free_acceleration, quaternion, optical_time, markers_m,
                   marker_residuals, rotation_to_target, time_offset_s):
    """Build [T,7,6] features and [T,3] velocity targets for one accepted segment.

    The IMU endpoint arrays use the order NODES. Xsens acceleration is already
    gravity-removed and expressed in its common frame. Quaternions are wxyz.
    The marker axis is ordered Pelvis1, Pelvis2, Pelvis3, Pelvis4.
    """
    time = np.asarray(time, dtype=np.float64)
    acceleration = np.asarray(free_acceleration, dtype=np.float64)
    quaternion = np.asarray(quaternion, dtype=np.float64)
    optical_time = np.asarray(optical_time, dtype=np.float64)
    markers = np.asarray(markers_m, dtype=np.float64)
    residuals = np.asarray(marker_residuals)
    if time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("IMU endpoint times must be finite and strictly increasing")
    if optical_time.ndim != 1 or len(optical_time) < 2 or not np.isfinite(optical_time).all() or np.any(np.diff(optical_time) <= 0):
        raise ValueError("Optical endpoint times must be finite and strictly increasing")
    if acceleration.shape != (len(time), 7, 3) or quaternion.shape != (len(time), 7, 4):
        raise ValueError("Expected acceleration[N,7,3] and quaternion[N,7,4]")
    if markers.shape != (len(optical_time), 4, 3) or residuals.shape != markers.shape[:2]:
        raise ValueError("Expected optical markers[M,4,3] and residuals[M,4]")
    if not np.isfinite(acceleration).all() or not np.isfinite(quaternion).all():
        raise ValueError("Missing IMU inputs split a segment before calling this function")
    valid = np.isfinite(markers).all(axis=(1, 2))
    valid &= np.isfinite(residuals).all(axis=1) & (residuals >= 0).all(axis=1)
    optical = dict(time=time, mocap_time=optical_time, position=markers.mean(axis=1),
                   position_valid=valid)
    position, good = aligned_positions(optical, time_offset_s)
    if not good.all():
        raise ValueError("Unavailable optical reference at one or more IMU endpoints")

    # Match the frozen compact cache: cast to float32 before the frame rotation.
    raw = np.empty((len(time) - 1, 7, 6), dtype=np.float32)
    raw[..., :3] = (acceleration[:-1] + acceleration[1:]) * 0.5
    for node in range(7):
        raw[:, node, 3:] = angular_velocity(quaternion[:, node], time, "wxyz")
    dt = np.diff(time)
    return rotated_features(raw, rotation_to_target), position, np.diff(position, axis=0) / dt[:, None], dt

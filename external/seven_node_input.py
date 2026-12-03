"""Study-specific Kuopio sensor calibration and resampling for frozen seven-node encoding."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


class NoSupport(Exception):
    pass


@dataclass
class Trial:
    t: np.ndarray
    quaternion: np.ndarray  # scipy xyzw, sensor->Xsens world
    accel: np.ndarray       # free acceleration in Xsens world m/s²
    valid: np.ndarray       # seven synchronized valid intervals on original H5 index
    angular_speed: np.ndarray


def calibrate(data,lo,hi):
    """Causal standing and heading calibration in the same continuous sensor span as the segment."""
    if not np.all(data.valid[lo:hi]):raise NoSupport('accepted_segment_has_invalid_imu')
    gaps=np.flatnonzero(~data.valid[:lo])
    block_start=int(gaps[-1]+1) if len(gaps) else 0
    # Static must be found near trial inception (documented neutral start). Never use the final quiet pose.
    latest=min(hi-50,75)
    neutral=None
    accel_mid=(data.accel[:-1]+data.accel[1:])/2
    for i in range(block_start,latest+1):
        sl=slice(i,i+50)
        if (data.valid[sl].all() and np.max(data.angular_speed[sl])<0.6 and
                np.max(np.linalg.norm(accel_mid[sl],axis=2))<1.5):
            neutral=i
            break
    if neutral is None:raise NoSupport('no_verified_neutral_0p5s_near_trial_start_in_same_span')
    stop=neutral+50
    static=slice(neutral,stop+1)
    bias=data.accel[static].mean(0)
    q_static=np.stack([Rotation.from_quat(data.quaternion[static,n]).mean().as_matrix() for n in range(7)])
    # Two independent aggregates must agree on horizontal travel after leaving the known neutral stance.
    # All values used precede or coincide with the first eligible output.
    velocity=np.zeros((7,3)); disp=np.zeros((7,3))
    ready=None
    for i in range(stop,min(hi,stop+400)):
        if not data.valid[i]:raise NoSupport('gap_between_static_and_heading')
        dt=data.t[i+1]-data.t[i]
        dv=(accel_mid[i]-bias)*dt
        disp+=(velocity+.5*dv)*dt
        velocity+=dv
        pelvis=disp[0,:2];feet=disp[[5,6],:2].mean(0)
        lp,lf=np.linalg.norm(pelvis),np.linalg.norm(feet)
        if lp>=.30 and lf>=.25 and np.dot(pelvis,feet)/(lp*lf)>=np.cos(np.deg2rad(25)):
            ready=i+1
            axis=pelvis/lp+feet/lf
            axis/=np.linalg.norm(axis)
            break
    if ready is None:raise NoSupport('unconfirmed_inertial_heading_within_4s_of_neutral')
    fwd=np.array([axis[0],axis[1],0.])
    up=np.array([0.,0.,1.]);left=np.cross(up,fwd)
    basis=np.stack([left,up,fwd],axis=1)
    np.testing.assert_allclose(basis.T@basis,np.eye(3),atol=1e-10)
    assert np.isclose(np.linalg.det(basis),1.)
    return basis,bias,q_static,ready,dict(neutral_start=neutral,neutral_stop=stop,heading_ready=ready,
        heading_xsens=fwd.tolist(),heading_pelvis_feet_deg=float(np.rad2deg(np.arccos(np.clip(np.dot(pelvis,feet)/(lp*lf),-1,1)))),
        heading_pelvis_m=float(lp),heading_midfeet_m=float(lf),heading_method='mean of signed normalized pelvis and midfeet displacements')


def native_input(data,lo,hi):
    basis,bias,static,ready,meta=calibrate(data,lo,hi)
    first=max(lo,ready)
    if first>=hi:raise NoSupport('calibration_leaves_no_frames')
    native_t=data.t[first]+np.arange(int(np.floor(60*(data.t[hi]-data.t[first])+1e-8))+1)/60.
    native_t=np.minimum(native_t,data.t[hi])
    samples=data.t[first:hi+1]
    if native_t.size<2:raise NoSupport('less_than_two_native_frames')
    seq=np.empty((len(native_t),7,9),dtype=np.float32)
    for n in range(7):
        ori=Slerp(samples,Rotation.from_quat(data.quaternion[first:hi+1,n]))(native_t).as_matrix()
        bone=basis.T @ ori @ static[n].T @ basis
        seq[:,n,:6]=bone[:,:,:2].transpose(0,2,1).reshape(-1,6)
        accel=np.stack([np.interp(native_t,samples,data.accel[first:hi+1,n,j]) for j in range(3)],axis=1)
        seq[:,n,6:]=(accel-bias[n])@basis
    if not np.isfinite(seq).all(): raise RuntimeError('unexpected nonfinite seven-node sequence')
    meta.update(native_first_s=float(native_t[0]),native_last_s=float(native_t[-1]),frames=len(native_t),
                native_hz=60.,right_interpolation_future_s_max=.01,
                mode='reset at max(segment first, causal heading ready), stationary mean accelerometer offset removed')
    return native_t,seq,basis,meta


def interval_means(native_t, features, ranges):
    """Analytic piecewise-linear integrals: exact boundary interpolation and trapezoidal time means."""
    y=np.asarray(features,dtype=np.float64).reshape(len(native_t),-1)
    t=np.asarray(native_t,dtype=float)
    if not np.all(np.diff(t)>0):raise ValueError('nonmonotone native time')
    cumulative=np.vstack([np.zeros(y.shape[1]),np.cumsum((y[:-1]+y[1:])*.5*np.diff(t)[:,None],axis=0)])
    def integral(ts):
        if np.any(ts<t[0]-1e-9) or np.any(ts>t[-1]+1e-9):raise ValueError('requested window exceeds native support')
        ts=np.clip(ts,t[0],t[-1])
        i=np.clip(np.searchsorted(t,ts,side='right')-1,0,len(t)-2)
        h=(ts-t[i])[:,None]
        return cumulative[i]+h*y[i]+.5*h*h*(y[i+1]-y[i])/np.diff(t)[i,None]
    bounds=np.array(ranges,dtype=float)
    return ((integral(bounds[:,1])-integral(bounds[:,0]))/(bounds[:,1]-bounds[:,0])[:,None]).astype(np.float32)

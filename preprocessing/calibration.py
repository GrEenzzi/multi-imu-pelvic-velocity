"""Train-only constant frame/time calibration with held-out sanity checks.

The pelvis IMU and fixed four-marker centroid are distinct physical points.
Their acceleration agreement is a diagnostic, not an exact rigid-body model or
an independent metrological calibration. No test trial is read by this module.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json

import h5py
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class CalibrationProtocol:
    version: str = 'constant_so3_latency_v1'
    sample_interval_s: float = .01
    smoothing_window: int = 21
    smoothing_polynomial: int = 3
    lag_bound_s: float = .10
    lag_step_s: float = .01
    minimum_trial_intervals: int = 100
    minimum_train_subjects: int = 3
    minimum_validation_subjects: int = 2
    minimum_trials_per_subject: int = 3
    minimum_source_eigen_ratio: float = .01
    maximum_train_normalized_rmse: float = .50
    maximum_validation_normalized_rmse: float = .65
    minimum_validation_vector_cosine: float = .70
    maximum_train_subject_rotation_p90_deg: float = 15.
    maximum_train_subject_rotation_deg: float = 30.
    maximum_validation_subject_rotation_p90_deg: float = 20.
    maximum_validation_subject_rotation_deg: float = 35.
    maximum_identifiable_trial_rotation_p90_deg: float = 25.
    minimum_identifiable_trial_fraction: float = .80
    near_optimal_excess_target_energy_fraction: float = .01
    maximum_near_optimal_lag_width_s: float = .04
    maximum_validation_lag_disagreement_s: float = .02

    def lags(self):
        n = int(round(self.lag_bound_s / self.lag_step_s))
        if n < 1 or not np.isclose(n*self.lag_step_s, self.lag_bound_s):
            raise ValueError('lag bound must be a positive multiple of lag step')
        return np.arange(-n, n+1, dtype=float)*self.lag_step_s

    def description(self):
        value = asdict(self)
        value.update(
            weighting='time mean within trial; equal trials within subject; equal subjects',
            fit='one proper SO(3) rotation plus one constant lag, fitted on train only',
            reference='identity rotation and zero lag on exactly the same eligible samples',
            lag_sign='compare IMU at t with Vicon acceleration at t + time_offset_s',
            interpolation='linear between adjacent valid smoothed C3D endpoints only',
            smoothing='21-point order-3 Savitzky-Golay: d2(position), smooth(IMU acceleration); trim ten samples at each gap/edge',
            thresholds_status='predeclared conservative engineering sanity criteria; not a calibrated accuracy guarantee',
            physical_limitation='pelvis IMU and marker-centroid lever-arm/soft-tissue differences remain',
            deployment='same training-fitted transform for every unseen subject/trial; no per-test fitting',
        )
        return value


def _segments(mask, time, dt):
    """Half-open continuous valid runs; irregular sampling creates a boundary."""
    mask = np.asarray(mask, bool)
    time = np.asarray(time, float)
    starts, start = [], None
    for i, good in enumerate(mask):
        gap = i > 0 and not np.isclose(time[i]-time[i-1], dt, atol=1e-7, rtol=0)
        if start is not None and (not good or gap):
            starts.append((start, i)); start = None
        if good and start is None:
            start = i
    if start is not None:
        starts.append((start, len(mask)))
    return starts


def _smooth_valid(value, time, mask, protocol, derivative):
    value, time = np.asarray(value, float), np.asarray(time, float)
    if value.shape != (len(time), 3) or len(mask) != len(time):
        raise ValueError('smoothing requires matching time, vector, and validity arrays')
    mask = np.asarray(mask, bool) & np.isfinite(value).all(axis=1)
    result = np.full_like(value, np.nan, dtype=float)
    half = protocol.smoothing_window//2
    if protocol.smoothing_window % 2 != 1 or protocol.smoothing_polynomial < derivative:
        raise ValueError('invalid fixed smoothing protocol')
    for lo, hi in _segments(mask, time, protocol.sample_interval_s):
        if hi-lo < protocol.smoothing_window:
            continue
        filtered = savgol_filter(value[lo:hi], protocol.smoothing_window,
            protocol.smoothing_polynomial, deriv=derivative,
            delta=protocol.sample_interval_s, axis=0, mode='interp')
        result[lo+half:hi-half] = filtered[half:len(filtered)-half]
    return result


def _interpolate_valid(time, values, query):
    time, values, query = np.asarray(time), np.asarray(values), np.asarray(query)
    hi = np.searchsorted(time, query, side='right'); lo = hi-1
    # Exact final endpoint uses the last interval; no extrapolation.
    last = np.isclose(query, time[-1], atol=1e-10, rtol=0)
    lo[last], hi[last] = len(time)-2, len(time)-1
    good = (lo >= 0) & (hi < len(time))
    ix = np.flatnonzero(good)
    good[ix] &= np.isfinite(values[lo[ix]]).all(1) & np.isfinite(values[hi[ix]]).all(1)
    result = np.full((len(query), 3), np.nan)
    ix = np.flatnonzero(good)
    alpha = (query[ix]-time[lo[ix]])/(time[hi[ix]]-time[lo[ix]])
    result[ix] = values[lo[ix]]*(1-alpha[:, None])+values[hi[ix]]*alpha[:, None]
    return result


def trial_moments(trial, subject_id, trial_key, protocol=None):
    """Sufficient moments on identical support for every candidate lag.

    Only the pelvis acceleration enters calibration. Other sensors cannot
    implicitly change the deployment's orientation reference.
    """
    protocol = protocol or CalibrationProtocol()
    t = np.asarray(trial['time'], float)
    mt = np.asarray(trial['mocap_time'], float)
    if np.any(np.diff(t) <= 0) or np.any(np.diff(mt) <= 0):
        raise ValueError('calibration timestamps must be strictly increasing')
    xraw = np.asarray(trial['x'], float)[:, 0, :3]
    imu_valid = np.asarray(trial['observation_mask'], bool)[:, 0]
    interval_time = (t[:-1]+t[1:])/2
    source = _smooth_valid(xraw, interval_time, imu_valid, protocol, 0)
    target = _smooth_valid(trial['position'], mt, trial['position_valid'], protocol, 2)
    lags = protocol.lags()
    ys = np.stack([_interpolate_valid(mt, target, interval_time+lag) for lag in lags])
    valid = np.isfinite(source).all(1) & np.isfinite(ys).all(axis=(0, 2))
    n = int(valid.sum())
    if n < protocol.minimum_trial_intervals:
        return None, dict(subject_id=int(subject_id), trial_key=trial_key,
            reason='insufficient_common_valid_calibration_support', eligible_intervals=n)
    x, ys = source[valid], ys[:, valid]
    xx = x.T@x/n
    xy = np.einsum('ni,lnj->lij', x, ys)/n
    yy = np.einsum('lni,lnj->lij', ys, ys)/n
    return dict(subject_id=int(subject_id), trial_key=trial_key, n_intervals=n,
                xx=xx, xy=xy, yy=yy), None


def proper_rotation(cross_moment):
    """Minimize E||R x - y||^2 with R in SO(3), without bias or scale."""
    c = np.asarray(cross_moment, float)
    if c.shape != (3, 3) or not np.isfinite(c).all():
        raise ValueError('finite 3x3 cross moment required')
    u, singular, vt = np.linalg.svd(c)
    sign = np.linalg.det(vt.T@u.T)
    rotation = vt.T@np.diag([1., 1., sign])@u.T
    return rotation, singular


def _aggregate(records):
    """Equal full trials within subject, then equal subjects."""
    by_subject = defaultdict(list)
    for record in records:
        by_subject[record['subject_id']].append(record)
    if not by_subject:
        return None, {}
    means = {sid: {key: np.mean([r[key] for r in rows], axis=0)
                   for key in ('xx', 'xy', 'yy')} for sid, rows in by_subject.items()}
    pooled = {key: np.mean([r[key] for r in means.values()], axis=0)
              for key in ('xx', 'xy', 'yy')}
    return pooled, means


def _score(moment, rotation, lag_index):
    ex = float(np.trace(moment['xx'])); ey = float(np.trace(moment['yy'][lag_index]))
    dot = float(np.trace(rotation@moment['xy'][lag_index]))
    mse_vector = max(0., ex+ey-2*dot)
    return dict(coordinate_rmse_mps2=float(np.sqrt(mse_vector/3)),
                normalized_rmse=float(np.sqrt(mse_vector/ey)) if ey > 1e-12 else None,
                vector_cosine=dot/np.sqrt(ex*ey) if min(ex, ey) > 1e-12 else None,
                source_energy_m2ps4=ex, target_energy_m2ps4=ey,
                vector_mse_m2ps4=mse_vector,
                source_target_rms_ratio=float(np.sqrt(ex/ey)) if ey > 1e-12 else None)


def _eigen_ratio(moment):
    e = np.linalg.eigvalsh(moment['xx'])
    return float(max(0., e[0])/e[-1]) if e[-1] > 1e-12 else 0.


def _rotation_degrees(a, b):
    return float(np.degrees(Rotation.from_matrix(a@b.T).magnitude()))


def _best_fit(moment, lags):
    records = []
    for i, lag in enumerate(lags):
        r, singular = proper_rotation(moment['xy'][i])
        records.append(dict(time_offset_s=float(lag), rotation=r,
                            score=_score(moment, r, i), singular=singular))
    # Fixed grid tie rule: lower loss, then smaller absolute offset, then offset.
    best = min(range(len(lags)), key=lambda i: (records[i]['score']['vector_mse_m2ps4'], abs(lags[i]), lags[i]))
    return best, records


def calibrate_moments(train_records, validation_records, fit_subject_ids,
                      validation_subject_ids, protocol=None, exclusions=None):
    """Select using train moments only; validation is never an optimizer input."""
    protocol = protocol or CalibrationProtocol(); lags = protocol.lags()
    fit_subject_ids = sorted(int(s) for s in fit_subject_ids)
    validation_subject_ids = sorted(int(s) for s in validation_subject_ids)
    if set(fit_subject_ids) & set(validation_subject_ids):
        raise ValueError('calibration train/validation subjects overlap')
    if any(r['subject_id'] not in fit_subject_ids for r in train_records):
        raise ValueError('nontraining subject supplied to calibration fit')
    if any(r['subject_id'] not in validation_subject_ids for r in validation_records):
        raise ValueError('nonvalidation subject supplied to calibration validation')
    train, train_people = _aggregate(train_records)
    validation, validation_people = _aggregate(validation_records)
    result = dict(status='blocked', time_offset_s=None, rotation_to_target=None,
        fit_subject_ids=fit_subject_ids, validation_subject_ids=validation_subject_ids,
        protocol=protocol.description(), test_used=False,
        diagnostics={'exclusions':exclusions or [],'train_trials':len(train_records),
                     'validation_trials':len(validation_records)}, checks={}, blockers=[])
    if train is None or validation is None:
        result['blockers']=['no_eligible_train_or_validation_calibration_data']
        return result
    best, train_grid = _best_fit(train, lags)
    r = train_grid[best]['rotation']; lag = float(lags[best])
    result.update(time_offset_s=lag, rotation_to_target=r.tolist())
    zero = int(np.argmin(abs(lags)))
    train_score = _score(train,r,best); validation_score = _score(validation,r,best)
    val_best, _ = _best_fit(validation,lags)
    near = np.array([row['score']['vector_mse_m2ps4'] <=
        train_score['vector_mse_m2ps4'] + protocol.near_optimal_excess_target_energy_fraction*train_score['target_energy_m2ps4']
        for row in train_grid])
    near_width = float(np.ptp(lags[near]))
    person_rows, trial_rows = [], []
    for partition, moments, original in [('train',train_people,train_records),('val',validation_people,validation_records)]:
        for sid,moment in sorted(moments.items()):
            own,grid = _best_fit(moment,lags)
            rp,_=proper_rotation(moment['xy'][best])
            person_rows.append(dict(partition=partition,subject_id=sid,
                n_trials=sum(x['subject_id']==sid for x in original),
                eigen_ratio=_eigen_ratio(moment), rotation_difference_deg=_rotation_degrees(rp,r),
                own_best_lag_s=float(lags[own]), own_best_rotation_difference_deg=_rotation_degrees(grid[own]['rotation'],r),
                **_score(moment,r,best)))
        for row in original:
            own,_=proper_rotation(row['xy'][best])
            trial_rows.append(dict(partition=partition,subject_id=row['subject_id'],trial_key=row['trial_key'],
                n_intervals=row['n_intervals'],eigen_ratio=_eigen_ratio(row),
                rotation_difference_deg=_rotation_degrees(own,r),**_score(row,r,best)))
    identifiable = [d['rotation_difference_deg'] for d in trial_rows if d['eigen_ratio']>=protocol.minimum_source_eigen_ratio]
    identifiable_fraction = len(identifiable)/len(trial_rows)
    trial_p90 = float(np.quantile(identifiable,.9)) if identifiable else None
    train_angles = [d['rotation_difference_deg'] for d in person_rows if d['partition']=='train']
    val_angles = [d['rotation_difference_deg'] for d in person_rows if d['partition']=='val']
    checks = dict(
        train_subject_count=len(train_people)>=protocol.minimum_train_subjects,
        validation_subject_count=len(validation_people)>=protocol.minimum_validation_subjects,
        all_declared_train_subjects_present=set(train_people)==set(fit_subject_ids),
        all_declared_validation_subjects_present=set(validation_people)==set(validation_subject_ids),
        sufficient_trials_per_subject=all(d['n_trials']>=protocol.minimum_trials_per_subject for d in person_rows),
        sufficient_global_motion_excitation=_eigen_ratio(train)>=protocol.minimum_source_eigen_ratio,
        sufficient_subject_motion_excitation=all(d['eigen_ratio']>=protocol.minimum_source_eigen_ratio for d in person_rows),
        train_residual=train_score['normalized_rmse'] is not None and train_score['normalized_rmse']<=protocol.maximum_train_normalized_rmse,
        validation_residual=validation_score['normalized_rmse'] is not None and validation_score['normalized_rmse']<=protocol.maximum_validation_normalized_rmse,
        validation_vector_agreement=validation_score['vector_cosine'] is not None and validation_score['vector_cosine']>=protocol.minimum_validation_vector_cosine,
        train_subject_rotation_consistency=float(np.quantile(train_angles,.9))<=protocol.maximum_train_subject_rotation_p90_deg and max(train_angles)<=protocol.maximum_train_subject_rotation_deg,
        validation_subject_rotation_consistency=float(np.quantile(val_angles,.9))<=protocol.maximum_validation_subject_rotation_p90_deg and max(val_angles)<=protocol.maximum_validation_subject_rotation_deg,
        trial_motion_excitation=identifiable_fraction>=protocol.minimum_identifiable_trial_fraction,
        trial_rotation_consistency=trial_p90 is not None and trial_p90<=protocol.maximum_identifiable_trial_rotation_p90_deg,
        lag_interior=best not in (0,len(lags)-1),
        lag_identifiable=near_width<=protocol.maximum_near_optimal_lag_width_s+1e-10,
        validation_lag_agreement=abs(float(lags[val_best])-lag)<=protocol.maximum_validation_lag_disagreement_s+1e-10,
    )
    result['checks']={k:bool(v) for k,v in checks.items()}
    result['blockers']=[k for k,v in checks.items() if not v]
    result['status']='validated' if all(checks.values()) else 'blocked'
    result['diagnostics'].update(train_selected=train_score,validation_at_train_transform=validation_score,
        train_identity_zero_lag=_score(train,np.eye(3),zero),validation_identity_zero_lag=_score(validation,np.eye(3),zero),
        global_source_eigen_ratio=_eigen_ratio(train),near_optimal_lag_width_s=near_width,
        validation_diagnostic_optimal_lag_s=float(lags[val_best]),
        identifiable_trial_fraction=identifiable_fraction,identifiable_trial_rotation_p90_deg=trial_p90,
        subjects=person_rows,trials=trial_rows,
        lag_grid=[dict(time_offset_s=float(lags[i]),**row['score']) for i,row in enumerate(train_grid)])
    return result


def calibrate_h5(path,split,protocol=None,progress=None):
    protocol=protocol or CalibrationProtocol()
    ids={part:set(int(s) for s in split[part]) for part in ('train','val','test')}
    if any(ids[a]&ids[b] for a,b in [('train','val'),('train','test'),('val','test')]):
        raise ValueError('train/validation/test subject overlap')
    records={'train':[],'val':[]};exclusions=[];read_keys=[]
    with h5py.File(path,'r') as f:
        for part in ('train','val'):
            for sid in sorted(ids[part]):
                key=f'{sid:02d}'
                if key not in f['trials']:
                    exclusions.append(dict(partition=part,subject_id=sid,trial_key='',reason='subject_absent_from_source_cache'));continue
                for name in sorted(f['trials'][key]):
                    group=f['trials'][key][name]
                    # Selection is applied BEFORE any numerical data are read.
                    trial={k:group[k][:] for k in ('x','time','observation_mask','mocap_time','position','position_valid')}
                    fullkey=f'{key}/{name}';read_keys.append(fullkey)
                    moment,excluded=trial_moments(trial,sid,fullkey,protocol)
                    if excluded:exclusions.append(dict(partition=part,**excluded))
                    else:records[part].append(moment)
                if progress:progress(dict(partition=part,subject_id=sid,trials_read=len(read_keys)))
    result=calibrate_moments(records['train'],records['val'],ids['train'],ids['val'],protocol,exclusions)
    result['test_subject_ids_not_read']=sorted(ids['test'])
    result['read_trial_keys_sha256']=hashlib.sha256(json.dumps(read_keys,separators=(',',':')).encode()).hexdigest()
    result['diagnostics']['read_trial_count']=len(read_keys)
    return result

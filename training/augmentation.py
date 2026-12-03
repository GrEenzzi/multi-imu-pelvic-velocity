"""Reproducible segment-level artificial dropout and its interval masks."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

PERTURBATION_SEED = 2026110602

def keyed_rng(*parts: Any, base_seed: int = PERTURBATION_SEED) -> np.random.Generator:
    """Stable across processes and iteration order; never uses Python hash()."""
    encoded = json.dumps([base_seed, *parts], ensure_ascii=False,
                         sort_keys=True, separators=(",", ":")).encode("utf-8")
    entropy = np.frombuffer(hashlib.sha256(encoded).digest(), dtype="<u4")
    return np.random.default_rng(np.random.SeedSequence(entropy))

def _times(endpoint_times: Any) -> np.ndarray:
    time = np.asarray(endpoint_times, dtype=np.float64)
    if time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all():
        raise ValueError("finite endpoint_times[T+1] required")
    if np.any(np.diff(time) <= 0):
        raise ValueError("endpoint time must strictly increase")
    return time

def endpoint_fault_mask(endpoint_times: Any, original_mask: Any, fault: dict) -> np.ndarray:
    """Apply known dropout to raw endpoint availability before derivation."""
    time = _times(endpoint_times)
    original = np.asarray(original_mask)
    if original.shape != (len(time), 7) or original.dtype != np.bool_:
        raise ValueError("original_mask must be bool [T+1,7]")
    if not fault.get("eligible", False):
        raise ValueError(f"fault not eligible: {fault.get('exclusion_reason')}")
    node = int(fault["node_index"])
    if not 0 <= node < 7:
        raise ValueError("invalid node_index")
    result = original.copy()
    if fault["kind"] == "full":
        result[:, node] = False
    else:
        # Decimal clock equality gets a tiny tolerance, well below one sample.
        dropped = (time >= float(fault["start_s"]) - 1e-12) & (
            time < float(fault["end_s"]) - 1e-12)
        result[dropped, node] = False
    return result

def interval_mask_from_endpoints(endpoint_mask: Any) -> np.ndarray:
    """Both endpoints are dependencies of acceleration average and delta R."""
    valid = np.asarray(endpoint_mask)
    if valid.ndim != 2 or len(valid) < 2 or valid.dtype != np.bool_:
        raise ValueError("bool endpoint mask [T+1,K] required")
    return valid[:-1] & valid[1:]


AUGMENTATION_SEED = 2026111601
AUGMENTATION_PROTOCOL = {
    'version': 'v11_segment_endpoint_missing_v1',
    'seed': AUGMENTATION_SEED,
    'probabilities': {'clean': 0.5, 'full': 0.25, 'short': 0.25},
    'nodes': list(range(7)),
    'durations_s': [0.2, 0.5, 1.0],
    'short_start': 'uniform_among_fitting_actual_endpoints',
    'short_interval': '[start,end)',
    'minimum_margin_s': 0.0,
    'rng_key': 'seed_epoch_draw_subject_trial_segment_start_stop',
}


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def canonical_hash(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def checked_protocol(config=None):
    """Only the declared seed may be supplied; scientific choices are fixed."""
    supplied = dict(config or {})
    allowed = set(AUGMENTATION_PROTOCOL)
    unknown = set(supplied) - allowed
    if unknown:
        raise ValueError('Unknown augmentation fields: ' + ', '.join(sorted(unknown)))
    result = dict(AUGMENTATION_PROTOCOL)
    for key, value in supplied.items():
        if key != 'seed' and value != AUGMENTATION_PROTOCOL[key]:
            raise ValueError('Augmentation protocol differs at ' + key)
        result[key] = value
    if isinstance(result['seed'], bool) or not isinstance(result['seed'], int):
        raise ValueError('Augmentation seed must be an integer')
    return result


def training_fault(row, endpoint_times, epoch, draw_index, *, seed=AUGMENTATION_SEED,
                   enabled=True):
    """Select one fault for all windows of a segment exposure.

    The key excludes model/run identity, so the two augmented arms share the
    same fault. All random draws use a private NumPy generator. The existing
    sampler, model dropout, and loader generator retain their own streams.
    """
    time = np.asarray(endpoint_times, np.float64)
    if (time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all()
            or not np.all(np.diff(time) > 0)):
        raise ValueError('A segment needs strictly increasing finite endpoint times')
    identity = {
        'subject_id': str(row['subject_id']), 'trial_key': str(row['trial_key']),
        'segment_id': str(row['segment_id']),
        'start_interval': int(row['start_interval']),
        'stop_interval': int(row['stop_interval']),
        'epoch': int(epoch), 'draw_index': int(draw_index),
    }
    record = dict(identity, kind='clean', eligible=True, node_index=None,
                  start_s=None, end_s=None, duration_s=0.0,
                  include_last_endpoint=False, augmentation_seed=int(seed))
    if not enabled:
        return record
    rng = keyed_rng('v11_training_missing', identity, base_seed=int(seed))
    selection = float(rng.random())
    if selection < 0.5:
        return record
    record['node_index'] = int(rng.integers(7))
    if selection < 0.75:
        record.update(kind='full', start_s=float(time[0]), end_s=float(time[-1]),
                      duration_s=float(time[-1] - time[0]), include_last_endpoint=True)
        return record
    duration = float(rng.choice(AUGMENTATION_PROTOCOL['durations_s']))
    candidates = np.flatnonzero(time + duration <= time[-1] + 1e-12)
    if not len(candidates):
        raise ValueError('Accepted segment cannot accommodate the fixed training gap')
    start = float(time[int(rng.choice(candidates))])
    record.update(kind='short', start_s=start, end_s=start + duration,
                  duration_s=duration)
    return record


def apply_missingness(endpoint_times, endpoint_mask, observation_mask, fault):
    """Return fresh masks after endpoint AND propagation, keeping all intervals."""
    original = np.asarray(endpoint_mask)
    intervals = np.asarray(observation_mask)
    if original.dtype != np.bool_ or intervals.dtype != np.bool_:
        raise ValueError('Observation and endpoint masks must be boolean')
    if original.shape != (len(endpoint_times), 7) or intervals.shape != (len(endpoint_times) - 1, 7):
        raise ValueError('Expected seven-node endpoint and interval masks')
    if fault['kind'] == 'clean':
        perturbed = original.copy()
    else:
        perturbed = endpoint_fault_mask(endpoint_times, original, fault)
    observed = interval_mask_from_endpoints(perturbed) & intervals
    original_observed = interval_mask_from_endpoints(original) & intervals
    summary = {
        'removed_endpoint_values': int(np.count_nonzero(original & ~perturbed)),
        'removed_interval_values': int(np.count_nonzero(original_observed & ~observed)),
        'endpoint_mask_sha256': hashlib.sha256(perturbed.tobytes()).hexdigest(),
        'interval_mask_sha256': hashlib.sha256(observed.tobytes()).hexdigest(),
    }
    return perturbed, observed, summary


def normalized_observations(features, observed, mean, std):
    """Exclude unavailable NaN/Inf before arithmetic, then fill with exact zero."""
    values = np.asarray(features)
    mask = np.asarray(observed)
    centre, scale = np.asarray(mean), np.asarray(std)
    if values.shape != mask.shape + (6,) or centre.shape != (7, 6) or scale.shape != (7, 6):
        raise ValueError('Feature normalization expects [interval,7,6] inputs')
    if (mask.dtype != np.bool_ or not np.isfinite(centre).all()
            or not np.isfinite(scale).all() or not (scale > 0).all()):
        raise ValueError('Invalid feature mask or frozen normalization')
    if not np.isfinite(values[mask]).all():
        raise ValueError('Available feature contains NaN/Inf')
    safe_values = np.where(mask[..., None], values, centre)
    normalized = (safe_values - centre) / scale
    return np.where(mask[..., None], normalized, 0)

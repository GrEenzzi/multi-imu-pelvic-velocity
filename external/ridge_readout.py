"""Kuopio displacement readout for frozen window features. No pretrained network is imported."""
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class Readout:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray

    def predict_local(self, features):
        """Return local-frame displacement vectors in metres, shape (windows, 3)."""
        return ((features - self.feature_mean) / self.feature_scale) @ self.coef + self.intercept


def fit_readout(features, targets_local, subjects, trials):
    """Fit the frozen protocol's weighted ridge on the eligible TRAIN windows."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets_local, dtype=np.float64)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1] or y.shape != (len(x), 3):
        raise ValueError("Supply nonempty window features and three-component targets")
    if len(subjects) != len(x) or len(trials) != len(x):
        raise ValueError("Subject and trial labels must identify every training window")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Training inputs and targets must be finite")
    trial_ids = list(zip(subjects, trials))
    counts = Counter(trial_ids)
    by_subject = defaultdict(set)
    for subject, trial in trial_ids:
        by_subject[subject].add(trial)
    weights = np.array([1.0 / (len(by_subject) * len(by_subject[s]) * counts[s, t])
                        for s, t in trial_ids])
    # The population feature scale is unweighted. The fitting objective weights people equally.
    feature_mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale <= 10 * np.finfo(float).eps] = 1.0
    z = (x - feature_mean) / scale
    mean_z, mean_y = weights @ z, weights @ y
    centered_z = z - mean_z
    gram = centered_z.T @ (weights[:, None] * centered_z)
    gram.flat[::len(feature_mean) + 1] += 0.001
    rhs = centered_z.T @ (weights[:, None] * (y - mean_y))
    coef = np.linalg.solve(gram, rhs)
    return Readout(feature_mean, scale, coef, mean_y - mean_z @ coef)


def rotate_displacements(displacements, local_to_optical, *, to_local=False):
    """Transform a batch of local/world displacements, one proper rotation per window."""
    d = np.asarray(displacements, dtype=np.float64)
    r = np.asarray(local_to_optical, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != 3 or r.shape != (len(d), 3, 3):
        raise ValueError("Expected displacements (n, 3) and rotations (n, 3, 3)")
    if not np.isfinite(d).all() or not np.isfinite(r).all():
        raise ValueError("Displacements and rotations must be finite")
    if not (np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-5, rtol=0) and
            np.allclose(np.linalg.det(r), 1.0, atol=1e-5, rtol=0)):
        raise ValueError("Expected proper orthonormal rotations")
    return np.einsum("nij,nj->ni", r.transpose(0, 2, 1) if to_local else r, d)

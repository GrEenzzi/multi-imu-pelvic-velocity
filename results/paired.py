"""Subject-paired bootstrap from the frozen study for aligned participant-by-seed matrices.

Call contrast_stats(A, control, {}) on matching nonempty finite arrays of errors.
Keep participant ordering identical across arms, and sort participant IDs as unpadded
decimal strings to reproduce the original finite resampling stream.
"""
import numpy as np

BOOT_SEED = 2026110601
REPS = 10000


def directions(arr, prefix):
    return {prefix + "A_lower": int(np.count_nonzero(arr > 0)),
            prefix + "tie": int(np.count_nonzero(arr == 0)),
            prefix + "control_lower": int(np.count_nonzero(arr < 0))}


def contrast_stats(a, c, common):
    # Axes: subject × paired training seed. Regenerate the same draws per contrast.
    per_seed_a, per_seed_c = a.mean(axis=0), c.mean(axis=0)
    a_person, c_person = a.mean(axis=1), c.mean(axis=1)
    person_diff = c_person - a_person
    n_people, n_seeds = a.shape
    ix = np.random.default_rng(BOOT_SEED).integers(0, n_people, size=(REPS, n_people))
    boot = c_person[ix].mean(axis=1) - a_person[ix].mean(axis=1)
    lower, upper = np.quantile(boot, [0.025, 0.975])
    mean_a, mean_c = float(per_seed_a.mean()), float(per_seed_c.mean())
    sd = lambda x: float(x.std(ddof=1)) if n_seeds > 1 else None
    rel = 100 * (mean_c - mean_a) / mean_c if mean_c > 0 else None
    return dict(common, n_subjects=n_people, n_seeds=n_seeds,
                A_macro=mean_a, control_macro=mean_c, delta=float(person_diff.mean()),
                reduction_percent=rel, ci_low=float(lower), ci_high=float(upper),
                A_seed_sd=sd(per_seed_a), control_seed_sd=sd(per_seed_c),
                delta_seed_sd=sd(per_seed_c - per_seed_a),
                **directions(person_diff, "people_"), **directions(per_seed_c - per_seed_a, "seeds_"))

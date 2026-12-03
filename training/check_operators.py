"""Exercise the paper's input, loss, augmentation and integration operators using synthetic data."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from preprocessing.measurement import segment_arrays
from preprocessing.trajectory import merge_overlapping_predictions, trajectory_metrics, window_starts
from training.augmentation import apply_missingness, normalized_observations, training_fault
from training.losses import main_objective
from training.sampling import SegmentSampler


def main():
    intervals = 257
    t = np.arange(intervals + 1) / 100
    reference = np.array([0.6, -0.15, 0.01])
    markers = t[:, None, None] * reference + np.array(
        [[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, -0.1, 0.0]])
    q_xyzw = Rotation.from_rotvec(t[:, None] * [0., 0., 0.4]).as_quat()
    quaternion = np.repeat(q_xyzw[:, [3, 0, 1, 2]][:, None], 7, axis=1)
    free_acc = np.broadcast_to(np.array([0.0, 1.0, 0.5]), (len(t), 7, 3))
    Q = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    x, p, v, dt = segment_arrays(t, free_acc, quaternion, t - 0.01, markers,
                                 np.zeros(markers.shape[:2]), Q, -0.01)
    np.testing.assert_allclose(v, np.broadcast_to(reference, v.shape), atol=1e-12)
    expected = np.broadcast_to([-1., 0., 0.5, 0., 0., 0.4], x.shape)
    np.testing.assert_allclose(x, expected, atol=1e-6)
    starts = window_starts(intervals, cover_tail=True)
    assert starts == [0, 57]
    prediction = np.stack([v[s:s + 200] for s in starts])
    prediction[1, :, 0] += 0.1
    merged, count = merge_overlapping_predictions(starts, prediction, intervals)
    assert np.all(count[57:200] == 2)
    epe = trajectory_metrics(merged, p, dt)["epe_3d"]
    np.testing.assert_allclose(epe, (143 * 0.05 + 57 * 0.1) * 0.01, atol=1e-12)

    row = dict(subject_id="synthetic", trial_key="walk", segment_id="s",
               start_interval=0, stop_interval=intervals)
    sampler = SegmentSampler([row], seed=11, draws_per_epoch=64)
    kinds = set()
    for _, epoch, draw in sampler:
        fault = training_fault(row, t, epoch, draw)
        kinds.add(fault["kind"])
        ep, observed, _ = apply_missingness(t, np.ones((len(t), 7), bool),
                                            np.ones(x.shape[:2], bool), fault)
        np.testing.assert_array_equal(observed, ep[:-1] & ep[1:])
        normalized = normalized_observations(x, observed, np.zeros((7, 6)), np.ones((7, 6)))
        assert (normalized[~observed] == 0).all()
    assert kinds == {"clean", "short", "full"}

    error = torch.full((1, 200, 3), 0.2, requires_grad=True)
    output = dict(velocity=error, available=torch.ones(1, 200, dtype=torch.bool),
                  expert_velocity=error[:, :, None, :].expand(-1, -1, 3, -1),
                  expert_available=torch.ones(1, 200, 3, dtype=torch.bool))
    loss, _ = main_objective(output, torch.zeros_like(error), torch.full((1, 200), 0.01),
                             torch.zeros(3), torch.ones(3))
    torch.testing.assert_close(loss, torch.tensor(0.02 + 0.5 * 0.08 + 0.1 * 0.02))
    loss.backward()
    assert torch.isfinite(error.grad).all()
    print("Passed synthetic centroid, features, trajectory, sampler, dropout and loss checks.")


if __name__ == "__main__":
    main()

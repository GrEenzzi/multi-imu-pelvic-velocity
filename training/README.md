# Window grouping, training loss and node dropout

The main estimator uses independent 200-interval recurrent forwards. During training an update groups the windows from 32 sampled segments, with a tail window where necessary. The sampler draws a participant, then a trial, then an accepted segment uniformly at each level. Each update averages over its flattened windows. At evaluation, overlapping interval predictions are averaged before integration.

| Module | Contents and source in the frozen studies |
| --- | --- |
| [sampling.py](sampling.py) | Hierarchical segment sampler with an epoch-specific random stream and collator for flattened windows. Extracted from v8 `anthro_v8/data.py` lines 115–185. The sampler expects the ordered TRAIN segment-index records, including participant, trial, segment and start/stop interval. |
| [losses.py](losses.py) | Float32 physical-unit velocity and window-displacement Huber penalties from the data project's `anthro/training.py` lines 53–84. Available experts share the centroid supervision in v8 `anthro_v8/training.py` lines 48–63. The `main_objective` wrapper combines them with weights 1, 0.5 and 0.1. The main model has zero prefix and endpoint loss weights. |
| [augmentation.py](augmentation.py) | B's simulated single-node removal on an entire segment or for 0.2, 0.5 or 1.0 s, including the distinct all-observed condition. Extracted from v12 `anthro_v12/augmentation.py` and the base `anthro/perturbations.py` lines 24–38 and 88–115. The seed and draw identity determine the event. An interval is available only if both endpoints are available. |

The fused model output has normalized velocities `[batch,200,3]` and availability `[batch,200]`. Auxiliary predictions have shape `[batch,200,experts,3]` and a corresponding Boolean availability tensor. Supply the TRAIN velocity mean and standard deviation, physical target velocity in m/s and measured interval durations in seconds to `main_objective`. It returns the scalar differentiable total and component losses. `normalized_observations` uses the TRAIN seven-node feature statistics when preparing augmented inputs.

### CPU example

From the repository root, install NumPy, SciPy and PyTorch, then run

```sh
python -m training.check_operators
```

The example checks the centroid, quaternion-derived angular rate, frame rotation, partial overlap, integrated endpoint error, segment sampler, simulated dropout and the loss gradient. A separate local comparison using synthetic arrays reproduced the archived feature construction, overlap-averaged trajectory, 64 keyed dropout draws and the physical loss exactly. The [measurement README](../preprocessing/README.md) describes the coordinate and timing conventions.

Running a complete experimental training job also requires the Kuopio inputs, synchronized quality-accepted segments, original split and TRAIN-only normalization statistics. The example exercises these operators on generated data. Full training uses the model forward with hidden and cell states reset for each window.

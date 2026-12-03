# Multi-IMU pelvic velocity and short-horizon displacement

Research code for *Effects of Limb Length Inputs and Side-Specific Routing on Multi-IMU Estimates of Pelvic Velocity and Short-Horizon Displacement*.

Seven wearable IMUs on the posterior pelvis, thighs, shanks and feet provide motion features. Three regional experts share a velocity head and predict the three-dimensional velocity of the same Pelvis1–4 optical marker centroid. The study examines what individual thigh and shank lengths add given measured height, and how assigning the same measurements by side changes velocity and integrated position errors.

## Getting started

Python 3.10 or later is recommended. The main numerical table can be checked with the Python standard library alone.

```sh
python results/verify.py
```

For synthetic CPU examples of the estimator, training operators and measurement pipeline, install the packages below in a virtual environment. The archived training used PyTorch 2.7.0. Select the appropriate PyTorch distribution for your platform.

```sh
python -m pip install -r requirements-model.txt -r preprocessing/requirements.txt
python demo_model.py
python -m training.check_operators
```

The model example exercises a 200-interval window with seven six-channel observations and checks the A/H/G routes, masks and parameter counts. The training example checks the optical target, calibrated features, grouping, dropout, physical loss and integrated endpoint. Both use generated inputs and run without author checkpoints.

## Code and evidence

| Location | Contents |
| --- | --- |
| [model](model/README.md) | Estimator, matched primary arms and secondary anthropometry/augmentation models. A source-hash map records the adaptations made for portable imports. |
| [preprocessing](preprocessing/README.md) | Inertial interval features, optical reference velocities, frozen frame/time alignment, overlap averaging and integration. |
| [training](training/README.md) | Participant/trial/segment sampling, physical velocity and displacement losses, expert supervision and synthetic node dropout. |
| [configs](configs/) | Nine scientific configuration extracts for A, H and G at seeds 11, 23 and 37. H is named `A_height` in stored results. The extracts retain the recorded scientific options. Original configuration hashes are in [frozen_sources.csv](configs/frozen_sources.csv). |
| [results](results/) | Unrounded participant-macro errors by seed, paired intervals, three-seed means, a main-table verifier and the study's participant-paired bootstrap function. Velocity is in m/s. Displacement, trajectory and endpoint errors are in m. |
| [external](external/README.md) | Input adapters, Kuopio ridge readout and scoring of matched windows for single-pelvis EqNIO and the frozen seven-IMU IMUCoCo encoder. |
| [figures](figures/) | Editable TikZ for the sensor placement and model. From the repository root, run `pdflatex figures/model_structure.tex` with a TeX Live installation containing TikZ and newtx. |

A uses measured height and ipsilateral thigh/shank measurements. H holds the height, routes and availability indicators fixed and uses the four respective training means. G uses the same measurements as A and broadcasts all four lengths to each expert. The primary contrasts use H minus A for velocity RMSE and G minus A for endpoint error.

The three matched training seeds use one fixed participant split. The reserved split had been accessed in earlier development. The endpoint comparisons concern short laboratory walks. Published here are the numerical summaries and reusable method implementations. Repeating original training or recomputing predictions requires the underlying Kuopio recordings, prepared split and normalization assets and a suitable training environment. The public package omits participant records, per-window predictions, trained checkpoints and the laboratory job runners.

## Sources

Kuopio v1.0.0 is available from [Zenodo](https://doi.org/10.5281/zenodo.10559504). For the prior IPIN model, external implementations, fixed upstream revisions and asset terms, see [Related software and data](THIRD_PARTY.md).

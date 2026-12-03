# External displacement comparisons

The single-pelvis panel scored an EqNIO adaptation against the study's height-conditioned A-S1. The seven-IMU panel scored a Kuopio displacement readout on frozen IMUCoCo features against A-S7. Each panel uses the windows on which both methods returned an estimate for the same Pelvis1–4 optical centroid. See [upstream versions and asset sources](../THIRD_PARTY.md).

## Score window predictions

Supply one split per pair of CSV files. The first file contains A's predictions for every eligible 200-interval window. The second contains the comparator's supported subset. Both files use metre units and optical-frame coordinates.

```text
subject_id,trial_key,segment_id,start_interval,stop_interval,t0_s,t1_s,pred_x,pred_y,pred_z,target_x,target_y,target_z
```

```sh
python external/score_windows.py eligible_A.csv comparator.csv
```

The scorer checks keys, timestamps and optical targets, averages window squared errors within trial, averages across each person's trials, takes the square root, then averages participants. Three-axis scoring first averages the squared residual across coordinates. Vertical scoring uses the z-coordinate. It reports coverage and paired mean differences as comparator minus A. With the lower-coverage method as the second input it also covers the single-seed post hoc same-window comparison. For the three-model post hoc design, use `python external/score_windows.py eligible_A.csv mean_prior.csv --support encoder_head.csv`. The scorer evaluates A and the mean-prior comparator on the encoder-supported subset while keeping the complete A file as the coverage denominator.

These are the historical three-axis displacement RMSEs in metres for checking the scoring calculation. The released scoring code was compared with the frozen per-window files before publication. Participant-level prediction files require separately obtained data and model outputs.

| Split | Common / eligible | A-S1 | EqNIO adaptation | Common / eligible | A-S7 | IMUCoCo readout |
|---|---:|---:|---:|---:|---:|---:|
| Development VAL | 898 / 898 | 0.10692 | 0.21456 | 290 / 898 | 0.06034 | 0.22754 |
| Historically accessed reserved TEST | 1046 / 1046 | 0.09121 | 0.23710 | 500 / 1046 | 0.06185 | 0.17796 |

## Build inputs and fit the readout

- `pelvis_input.inertial_input` reorders a finite pelvis-window array from acceleration then angular rate into angular rate then specific force. It adds 9.81 m/s² on the upward acceleration axis. Supply these channels to the upstream EqNIO O(2) feature transformation in the Xsens frame used by the study.
- `seven_node_input.Trial` accepts synchronized times in seconds, orientation quaternions in SciPy xyzw format (sensor to Xsens world), Xsens free acceleration in m/s², an interval validity mask, and interval angular-speed magnitudes in rad/s. The node order is pelvis, left/right thigh, left/right shank, left/right foot. Arrays have shapes (N,), (N,7,4), (N,7,3), (N−1,) and (N−1,7). `native_input(trial, lo, hi)` uses 100-Hz trial indices and inclusive endpoint indices. It checks for a stationary interval and consistent heading, returns 60-Hz local-frame features and the heading basis, or raises `NoSupport`. Run the upstream encoder on supported input, then use `interval_means` to pool its output on exact eligible windows.
- `ridge_readout.fit_readout(features, targets_local, subjects, trials)` takes arrays of *training* window features and local-frame optical displacement targets. It returns an intercept and a coefficient matrix for three coordinates. Feature standardization uses all eligible TRAIN windows with equal weight. Ridge fitting weights people equally, trials equally within person, and windows equally within trial. The fixed ridge penalty is 0.001. The public implementation solves the same closed-form system in memory. For each window use the proper local-to-optical matrix supplied by the experimental frame calibration. With column vectors this matrix is the product of the TRAIN-fitted Xsens-to-optical rotation and the local-to-Xsens heading basis. `rotate_displacements(..., to_local=True)` prepares local training targets. Pass predictions from `Readout.predict_local` to `rotate_displacements` to return to optical coordinates.

The window scorer requires the Python standard library. The input and fitting routines use NumPy and the seven-node adapter additionally requires SciPy. The measured comparisons require the registered source data, compatible upstream implementations, model weights and encoder features. Both panels concern two-second displacement. The encoder comparison does not evaluate a native body-model trajectory.

## Source provenance

All four modules are study-specific calculations. `seven_node_input.py` extracts the original trial representation, calibration, native-input and integration functions; it accepts arrays in place of the original machine-specific data loader. The other modules expose portable in-memory equivalents of the numerical steps in these archived source files. The SHA-256 values identify the originals before extraction.

| Implementation | Frozen source and SHA-256 |
|---|---|
| Pelvis input ordering | v13 / eqnio/data.py · `3a62db016bbffd8070fe1ea40cec8d9a37ea707ce5bae8ed3bdcc7c675b50a2f` |
| Encoder input calibration and feature pooling | v14 / imucoco/input_adapter.py · `24e4349ae14629f82008dbd76bb7c02d015a9cdce0194ab2a702702286f925e3` |
| Ridge readout and displacement-frame transforms | v14 / common/head.py · `5e3cf200fbf6aaec71564549cdc7f77bd2220e8ab82ade0208e99193de5bdb7f` |
| Window score calculation and same-window comparison | v13 / scoring/independent.py · `2b9824fc9806e3c61a20d335a220f1e94b54403dbf2ae3b1be6b85553fcb1cfe`; v15 / scripts/score.py · `d286517ad720e5f633e869e78c029ed2f252ddf4ca7d6b43b93655b603b4a901` |

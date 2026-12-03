# Measurement and short-trajectory operators

`measurement.segment_arrays` starts with a synchronized, quality-accepted segment. It returns inertial features, aligned reference positions, reference velocities and interval durations. The function accepts the following arrays.

| Input | Shape, units and convention |
| --- | --- |
| `time` | N common IMU endpoint times in seconds. Split gaps and corrupt observations before calling. |
| `free_acceleration` | N × 7 × 3 in m/s². Xsens gravity-removed acceleration in the common Xsens frame. |
| `quaternion` | N × 7 × 4 scalar-first sensor-to-common orientations, from the manufacturer's orientation filter. |
| `optical_time`, `markers_m`, `marker_residuals` | M optical timestamps in seconds, M × 4 × 3 coordinates in metres and M × 4 residual flags. The four points are Pelvis1–4. All four positions and residuals must be finite, with nonnegative residuals on both sides of each interpolation. |
| `rotation_to_target`, `time_offset_s` | A proper rotation from Xsens common axes to optical axes and a shift in seconds. Query the optical reference at IMU time plus the offset. |

The nodes are ordered pelvis, left thigh, right thigh, left shank, right shank, left foot and right foot. Each interval contains the mean of its endpoint accelerations and the rotation increment expressed as an angular velocity in rad/s. The optical marker centroid is interpolated at the aligned endpoint times. Its adjacent position differences divided by measured interval durations give the target. The operator returns features before TRAIN normalization.

[Fixed frame parameters](fixed_frame.json) retain only the fitted rotation and time shift from the Kuopio recording protocol. Their use assumes the same data and frame convention. The original [calibration implementation](calibration.py) includes the TRAIN-only fit and validation checks. Its HDF5 entry point expects the study's prepared trial schema.

[Trajectory operators](trajectory.py) return window starts, merge repeated predictions on each interval, and integrate from the reference start in float64. Standard window metrics use stride 200 without a tail. Whole-segment integration also includes an end-aligned 200-interval window when needed. The 3D trajectory RMSE excludes the shared starting point. The returned EPE is the Euclidean error at the true final endpoint.

### Frozen source locations

- The original data project implements quaternion increments in `anthro/data.py` lines 132–155 and four-marker validity and centroid construction in lines 214–241.
- `anthro/compact.py` lines 11–42, 45–58, and 87–99 implement endpoint-to-interval features, optical interpolation, frame rotation and window starts. The public array adapter begins after tick synchronization and segment quality selection.
- `anthro/metrics.py` lines 146–197 implement shared-interval merging and the segment metrics. `anthro/calibration.py` is included verbatim.
- Kuopio recordings, timestamps, markers, residuals and participant measurements are available from the original [Kuopio dataset](https://doi.org/10.5281/zenodo.10559504). The synthetic checks use generated arrays.

# Matched seven-IMU results

The three CSV files are the unrounded, aggregate outputs of the frozen A/H/G analysis. There are seven development participants and eight participants in the historically accessed reserved split. Each model was evaluated at training seeds 11, 23 and 37.

| Table | Observation represented by a row |
| --- | --- |
| [paper_table.csv](paper_table.csv) | One model on one split averaged over the three seeds. The four error columns give velocity RMSE (m/s), 2-s window displacement RMSE (m), trajectory RMSE (m) and segment endpoint error (m). |
| [per_seed.csv](per_seed.csv) | One comparison, metric, split and training seed. Each arm's macro error averages the participant scores. |
| [paired_intervals.csv](paired_intervals.csv) | A paired contrast over the seeds in the indicated group. Participants are resampled as paired units after averaging their matched training seeds. The 95% percentile intervals use 10,000 resamples and are exploratory, with no correction for multiple comparisons. |

In the stored tables, `delta` is the control error minus the A error. Positive H−A favors A over the height-preserving mean-length control. Positive G−A favors A over broadcast routing. The `reduction_percent` column uses the control macro error as denominator. The `new_23_37` group in the routing comparison refers to the two added seeds.

Run `python results/verify.py` from the repository root to reconstruct all 24 means from the per-seed table. The calculation requires no training data, weights or Python packages. For new paired participant-level matrices, [paired.py](paired.py) provides the numerical bootstrap kernel used in the study.

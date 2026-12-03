"""Recalculate the 24 main-table means from the matched per-seed results."""
import csv
import math
import statistics
from pathlib import Path

REPORTS = Path(__file__).resolve().parent


def load_table(name):
    with (REPORTS / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_primary_results():
    seed_rows = load_table("per_seed.csv")
    macro_rows = load_table("paper_table.csv")
    metrics = ("velocity_rmse", "displacement_rmse", "trajectory_rmse_3d", "epe_3d")
    expected_arms = {(split, arm) for split in ("val", "test") for arm in ("A", "A_height", "G")}
    if len(macro_rows) != 6 or {(r["partition"], r["arm"]) for r in macro_rows} != expected_arms:
        raise ValueError("Unexpected primary table layout")
    for row in macro_rows:
        comparison = "H-A" if row["arm"] == "A_height" else "G-A"
        value_column = "A_macro" if row["arm"] == "A" else "control_macro"
        for metric in metrics:
            group = [r for r in seed_rows if r["partition"] == row["partition"]
                     and r["comparison"] == comparison and r["metric"] == metric]
            if sorted(int(r["seed"]) for r in group) != [11, 23, 37]:
                raise ValueError(f"Unexpected seed set for {row['arm']} and {metric}")
            value = statistics.mean(float(r[value_column]) for r in group)
            if not math.isclose(value, float(row[metric]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Table mismatch for {row['partition']}, {row['arm']}, {metric}")
    return len(macro_rows) * len(metrics)


if __name__ == "__main__":
    print(f"Verified all {check_primary_results()} three-seed table means.")

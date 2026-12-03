"""Score displacement on the windows shared by two estimators in one split."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def load_predictions(path):
    """Read accepted 200-interval predictions in metres in the optical frame."""
    windows = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            start, stop = int(row["start_interval"]), int(row["stop_interval"])
            key = (int(row["subject_id"]), row["trial_key"], int(row["segment_id"]), start, stop)
            times = tuple(float(row[k]) for k in ("t0_s", "t1_s"))
            predicted = tuple(float(row["pred_" + axis]) for axis in "xyz")
            target = tuple(float(row["target_" + axis]) for axis in "xyz")
            if key in windows or stop - start != 200 or times[1] <= times[0]:
                raise ValueError(f"Duplicate or invalid window: {key}")
            if not all(map(math.isfinite, times + predicted + target)):
                raise ValueError(f"Nonfinite prediction or reference: {key}")
            windows[key] = times, predicted, target
    if not windows:
        raise ValueError(f"Empty prediction file: {path}")
    return windows


def participant_errors(windows, keys):
    trials = defaultdict(list)
    for key in keys:
        _, predicted, target = windows[key]
        squared = [(estimate - reference) ** 2 for estimate, reference in zip(predicted, target)]
        trials[key[:2]].append((mean(squared), squared[2]))

    people = defaultdict(list)
    for (subject, _), rows in trials.items():
        people[subject].append([mean(col) for col in zip(*rows)])
    return {subject: [math.sqrt(mean(col)) for col in zip(*rows)] for subject, rows in people.items()}


def compare(reference, comparator, support=None):
    """The first map describes all eligible windows for that split and deployment."""
    if not comparator.keys() <= reference.keys():
        raise ValueError("Comparator includes windows outside the reference index")
    if support is not None and not support.keys() <= comparator.keys():
        raise ValueError("The supplied common support must be available in both methods")
    common = sorted(comparator if support is None else support)
    if not common:
        raise ValueError("No shared windows")
    for key in common:
        times_a, _, target_a = reference[key]
        other_rows = [comparator[key]]
        if support is not None:
            other_rows.append(support[key])
        for times_b, _, target_b in other_rows:
            if any(abs(a - b) >= 2e-6 for a, b in zip(times_a + target_a, times_b + target_b)):
                raise ValueError(f"Window time or optical target differs between methods: {key}")
    a = participant_errors(reference, common)
    b = participant_errors(comparator, common)
    output = {
        "eligible_windows": len(reference), "common_windows": len(common),
        "eligible_people": len({k[0] for k in reference}), "common_people": len(a),
    }
    for axis, label in enumerate(("three_axis", "vertical")):
        output[label] = {
            "reference_rmse_m": mean(v[axis] for v in a.values()),
            "comparator_rmse_m": mean(v[axis] for v in b.values()),
            "mean_comparator_minus_reference_m": mean(b[s][axis] - a[s][axis] for s in a),
            "people_with_lower_reference_error": sum(a[s][axis] < b[s][axis] for s in a),
        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Full eligible-window CSV from A at the same node count")
    parser.add_argument("comparator", type=Path, help="Comparator CSV for one split")
    parser.add_argument("--support", type=Path, help="Optional third CSV defining the supported windows")
    args = parser.parse_args()
    support = load_predictions(args.support) if args.support is not None else None
    print(json.dumps(compare(load_predictions(args.reference), load_predictions(args.comparator), support),
                     indent=2))

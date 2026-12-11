"""Combine the folds of a blocked K-fold run into one score.

Run from the project root after every fold of the Slurm job array has finished:
    python model_training/train_steering_angle/summarize_cv.py runs/cv_<array job id>

Reads <run>/fold*/save/result.json (written by train.py) and prints each fold's best validation
MAE next to the always-predict-0 baseline, then the mean and standard deviation over folds.
"""
import glob
import json
import os
import sys

import numpy as np


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    files = sorted(glob.glob(os.path.join(sys.argv[1], "fold*", "save", "result.json")))
    if not files:
        raise SystemExit(f"No fold*/save/result.json under {sys.argv[1]} (are the jobs finished?)")

    rows = [json.load(open(f)) for f in files]
    rows.sort(key=lambda r: r["fold"])
    arch = rows[0].get("arch", "pilotnet (TensorFlow)")
    params = f", {rows[0]['params']:,} parameters" if "params" in rows[0] else ""
    print(f"model: {arch}{params}")
    print(f"{rows[0]['split'].split(', fold')[0]}, augment={rows[0]['augment']}\n")
    print(f"{'fold':>4}{'train':>8}{'val':>7}{'best epoch':>12}{'model MAE':>12}{'predict-0 MAE':>16}")
    print("-" * 59)
    for r in rows:
        print(f"{r['fold']:>4}{r['num_train']:>8}{r['num_val']:>7}{r['best_epoch']:>12}"
              f"{r['best_val_mae_deg']:>12.2f}{r['predict0_val_mae_deg']:>16.2f}")
    print("-" * 59)

    mae = np.array([r["best_val_mae_deg"] for r in rows])
    zero = np.array([r["predict0_val_mae_deg"] for r in rows])
    print(f"{'mean ± std over ' + str(len(rows)) + ' folds':<31}{mae.mean():>6.2f} ± {mae.std(ddof=1) if len(rows) > 1 else 0:.2f}"
          f"{zero.mean():>11.2f} ± {zero.std(ddof=1) if len(rows) > 1 else 0:.2f}")
    expected = rows[0]["n_folds"]
    if len(rows) != expected:
        print(f"\nWarning: found {len(rows)} of {expected} folds; some jobs may have failed or are still running.")
    print("\nNote: each fold's best epoch is picked on its own validation frames, so these numbers are\n"
          "slightly optimistic. Report them as cross-validation scores, not as a held-out test score.")


if __name__ == "__main__":
    main()

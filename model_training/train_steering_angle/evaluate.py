"""Score a trained steering model on the validation set (by default the last 20% of the drive).

Run from the project root:
    python model_training/train_steering_angle/evaluate.py --checkpoint saved_models/regression_model/model.ckpt

Use the same --gap / --n-folds / --fold / --block-size as in training, so the same frames are
held out. Add --split train to score the training frames instead. Comparing the two tells you whether the
model failed to learn at all (bad on both) or memorised the training drive (good on train only).

Prints the mean absolute error (MAE) in degrees, overall and split by how sharp the real turn
was, next to a "dumb baseline" that always predicts 0 degrees (drive straight). A useful model
must beat that baseline, especially on the turns.
"""
import argparse
import csv

import numpy as np
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()

import driving_data  # noqa: E402
import model  # noqa: E402

RAD_TO_DEG = 180.0 / np.pi
# Buckets by how sharp the REAL steering-wheel angle was (absolute value, degrees)
BUCKETS = [(0, 10, "straight   0-10"), (10, 45, "gentle    10-45"), (45, 90, "medium    45-90"),
           (90, 180, "sharp    90-180"), (180, 10000, "very sharp >180")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="e.g. saved_models/regression_model/model.ckpt")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--csv", help="optional: save frame, true and predicted angle to this CSV file")
    p.add_argument("--split", choices=["val", "train"], default="val",
                   help="which part of the drive to score (default: val, the last 20%%)")
    p.add_argument("--gap", type=int, default=driving_data.GAP)
    p.add_argument("--n-folds", type=int, default=0, help="0 = time split; K > 1 = blocked K-fold")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--block-size", type=int, default=driving_data.BLOCK_SIZE)
    args = p.parse_args()

    split_kw = dict(gap=args.gap, n_folds=args.n_folds, fold=args.fold, block_size=args.block_size)
    paths, _ = driving_data.read_labels()
    images, val_angles, idx = driving_data.load_split(args.split, **split_kw)
    val_paths = [paths[i] for i in idx]
    print(f"Split: {driving_data.describe_split(args.n_folds, args.fold, args.gap, args.block_size)}")
    print(f"{args.split} set: {len(val_paths)} frames ({val_paths[0]} ... {val_paths[-1]})")

    with tf.Session() as sess:
        tf.train.Saver().restore(sess, args.checkpoint)
        preds = []
        for start in range(0, len(images), args.batch_size):
            batch = images[start:start + args.batch_size] / 255.0
            preds.append(sess.run(model.y, feed_dict={model.x: batch, model.keep_prob: 1.0}))

    true_deg = np.array(val_angles) * RAD_TO_DEG
    pred_deg = np.concatenate(preds).ravel() * RAD_TO_DEG
    err = np.abs(pred_deg - true_deg)
    zero_err = np.abs(true_deg)  # error of always predicting 0 degrees

    print(f"\nCheckpoint: {args.checkpoint}  (scored on: {args.split})")
    print(f"{'real angle (deg)':<18}{'frames':>8}{'model MAE':>12}{'predict-0 MAE':>16}")
    print("-" * 54)
    for lo, hi, name in BUCKETS:
        m = (np.abs(true_deg) >= lo) & (np.abs(true_deg) < hi)
        if m.any():
            print(f"{name:<18}{m.sum():>8}{err[m].mean():>12.2f}{zero_err[m].mean():>16.2f}")
    print("-" * 54)
    print(f"{'ALL':<18}{len(err):>8}{err.mean():>12.2f}{zero_err.mean():>16.2f}")
    print(f"\nRMSE: {np.sqrt(np.mean(err ** 2)):.2f} deg | largest error: {err.max():.1f} deg "
          f"| model's prediction range: {pred_deg.min():.0f} to {pred_deg.max():.0f} deg")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "true_deg", "pred_deg"])
            for path, t, pr in zip(val_paths, true_deg, pred_deg):
                w.writerow([path.split("/")[-1], f"{t:.3f}", f"{pr:.3f}"])
        print(f"Per-frame predictions saved to {args.csv}")


if __name__ == "__main__":
    main()

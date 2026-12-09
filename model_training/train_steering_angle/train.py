"""Train the NVIDIA-style steering-angle CNN.

Run from the project root:
    python model_training/train_steering_angle/train.py --epochs 30

Changes from the original version:
  * One epoch = one pass over the TRAINING images (the old code counted all images).
  * Time-based train/validation split (see driving_data.py).
  * After every epoch the WHOLE validation set is scored (MSE and mean absolute error in
    degrees) and the best model so far is kept in <out-dir>/best/.
  * Settings come from command-line arguments, and output is flushed so Slurm logs update live.
"""
import argparse
import os
import time

import numpy as np
import tensorflow
import tensorflow.compat.v1 as tf
from tensorflow.core.protobuf import saver_pb2

tf.disable_v2_behavior()

import driving_data  # noqa: E402
import model  # noqa: E402  (builds the network graph on import)

RAD_TO_DEG = 180.0 / np.pi


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--l2", type=float, default=0.001, help="L2 weight-decay strength")
    p.add_argument("--keep-prob", type=float, default=0.8, help="dropout keep probability while training")
    p.add_argument("--allow-cpu", action="store_true", help="train even if no GPU is usable (slow)")
    p.add_argument("--augment", action="store_true",
                   help="random left-right flips (angle negated) and brightness on training batches")
    p.add_argument("--out-dir", default="model_training/train_steering_angle/save")
    p.add_argument("--log-dir", default="model_training/train_steering_angle/logs")
    return p.parse_args()


def evaluate(sess, data, batch_size):
    """Score the full validation set. Returns (mse_radians, mae_degrees)."""
    preds = []
    for xs, _ in data.val_batches(batch_size):
        preds.append(sess.run(model.y, feed_dict={model.x: xs, model.keep_prob: 1.0}))
    preds = np.concatenate(preds)
    err = preds - data.val_y
    return float(np.mean(err ** 2)), float(np.mean(np.abs(err)) * RAD_TO_DEG)


def main():
    args = parse_args()
    gpus = tensorflow.config.list_physical_devices("GPU")
    print("GPUs visible to TensorFlow:", gpus, flush=True)
    if not gpus and not args.allow_cpu:
        raise SystemExit("No usable GPU (see CUDA errors above). Resubmit the job; "
                         "pass --allow-cpu to train on CPU anyway.")

    print("Settings:", vars(args), flush=True)
    data = driving_data.SteeringDataset(augment=args.augment)
    steps_per_epoch = data.num_train // args.batch_size
    print(f"train={data.num_train} val={data.num_val} steps/epoch={steps_per_epoch}", flush=True)

    # Loss = mean squared error + L2 regularisation on all weights
    train_vars = tf.trainable_variables()
    mse = tf.reduce_mean(tf.square(model.y_ - model.y))
    loss = mse + tf.add_n([tf.nn.l2_loss(v) for v in train_vars]) * args.l2
    train_step = tf.train.AdamOptimizer(args.learning_rate).minimize(loss)

    # TensorBoard: training loss every 10 steps, validation metrics every epoch
    tf.summary.scalar("train_loss", loss)
    train_summary = tf.summary.merge_all()
    val_mse_ph = tf.placeholder(tf.float32, [])
    val_mae_ph = tf.placeholder(tf.float32, [])
    val_summary = tf.summary.merge([tf.summary.scalar("val_mse", val_mse_ph),
                                    tf.summary.scalar("val_mae_deg", val_mae_ph)])

    saver = tf.train.Saver(write_version=saver_pb2.SaverDef.V2)
    os.makedirs(os.path.join(args.out_dir, "best"), exist_ok=True)

    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        writer = tf.summary.FileWriter(args.log_dir, graph=sess.graph)

        best_mae = float("inf")
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            data.shuffle()
            for step in range(steps_per_epoch):
                xs, ys = data.train_batch(args.batch_size)
                feed = {model.x: xs, model.y_: ys, model.keep_prob: args.keep_prob}
                if step % 10 == 0:
                    _, loss_val, summ = sess.run([train_step, loss, train_summary], feed_dict=feed)
                    writer.add_summary(summ, (epoch - 1) * steps_per_epoch + step)
                    if step % 100 == 0:
                        print(f"  epoch {epoch} step {step}/{steps_per_epoch} train_loss={loss_val:.4f}", flush=True)
                else:
                    sess.run(train_step, feed_dict=feed)

            val_mse, val_mae = evaluate(sess, data, args.batch_size)
            writer.add_summary(sess.run(val_summary, {val_mse_ph: val_mse, val_mae_ph: val_mae}), epoch)
            saver.save(sess, os.path.join(args.out_dir, "model.ckpt"))

            note = ""
            if val_mae < best_mae:
                best_mae = val_mae
                saver.save(sess, os.path.join(args.out_dir, "best", "model.ckpt"))
                note = "  <-- new best, saved"
            print(f"Epoch {epoch}/{args.epochs}: val_mse={val_mse:.4f} val_MAE={val_mae:.2f} deg "
                  f"({time.time() - t0:.0f}s){note}", flush=True)

        writer.close()

    print(f"\nDone. Best validation MAE: {best_mae:.2f} degrees")
    print(f"Best model: {os.path.join(args.out_dir, 'best', 'model.ckpt')}")
    print(f"TensorBoard: tensorboard --logdir={args.log_dir}")


if __name__ == "__main__":
    main()

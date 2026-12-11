"""Train a steering model in PyTorch: PilotNet as a control, or one of the transformer variants
(see transformer_models.py).

Run from the project root, e.g.
    python model_training/train_steering_transformer/train.py --arch hybrid
    python model_training/train_steering_transformer/train.py --arch vit --n-folds 5 --fold 0
On Ruche, scripts/train_transformer_cv.slurm runs all five folds of one --arch.
Quick check that the code runs (6,000 random frames, no dataset needed, CPU is fine):
    python model_training/train_steering_transformer/train.py --arch temporal --smoke

The data, the split (time split or blocked K-fold, with the purge gap) and the always-predict-0
baseline come from ../train_steering_angle/driving_data.py, exactly as for the TensorFlow PilotNet.
One difference for --arch temporal / vit_temporal: a frame is only used as a target if its whole window of past
frames lies in the same part of the drive (all train, or all validation). That drops the first
(seq_len - 1) * seq_stride frames after every boundary. The predict-0 baseline is computed on the
same frames, so the comparison stays fair.

Training: AdamW, 1 epoch of linear warm-up then cosine decay, MSE loss in radians (as PilotNet),
gradient clipping at 1.0, mixed precision (float16) on the GPU. The whole frame cache (1.8 GB of
uint8) is copied to the GPU once, and batches and augmentation are made there.

Outputs in --out-dir: best.pt and last.pt (weights + settings), val_predictions.csv, and
result.json with the same keys as the TensorFlow train.py, so summarize_cv.py works unchanged.
"""
import argparse
import contextlib
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "train_steering_angle"))
import driving_data  # noqa: E402
from transformer_models import ARCHS, PRETRAINED_ARCHS, TEMPORAL_ARCHS, build_model  # noqa: E402

RAD_TO_DEG = 180.0 / math.pi
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Same buckets as evaluate.py: how sharp the REAL steering-wheel angle was (absolute, degrees)
BUCKETS = [(0, 10, "straight   0-10"), (10, 45, "gentle    10-45"), (45, 90, "medium    45-90"),
           (90, 180, "sharp    90-180"), (180, 10000, "very sharp >180")]
SMOKE_STEPS = 20


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", choices=ARCHS, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=None,
                   help="default 64; 16 for vit_temporal (each sample is seq-len ViT frames)")
    p.add_argument("--lr", type=float, default=3e-4, help="peak learning rate")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--augment", action="store_true",
                   help="random left-right flips (angle negated) and brightness, as in the TF train.py")
    g = p.add_argument_group("transformer size (hybrid, temporal, vit_temporal)")
    g.add_argument("--d-model", type=int, default=128)
    g.add_argument("--layers", type=int, default=4)
    g.add_argument("--heads", type=int, default=4)
    g.add_argument("--dropout", type=float, default=0.1)
    g = p.add_argument_group("pretrained backbone (vit, vit_temporal)")
    g.add_argument("--backbone", default="deit_tiny_patch16_224",
                   help="timm model name, e.g. vit_small_patch14_dinov2.lvd142m (then use --img-size 126 378)")
    g.add_argument("--img-size", type=int, nargs=2, default=[128, 384], metavar=("H", "W"),
                   help="frames are upsampled to this size before the ViT")
    g.add_argument("--no-pretrained", action="store_true", help="start from random weights instead of ImageNet")
    g.add_argument("--backbone-lr-scale", type=float, default=0.1,
                   help="the pretrained backbone learns this much slower than the new head")
    g = p.add_argument_group("frame window (temporal, vit_temporal)")
    g.add_argument("--seq-len", type=int, default=8, help="frames per input window")
    g.add_argument("--seq-stride", type=int, default=3,
                   help="frames between window entries (8 entries x stride 3 span the last 22 frames)")
    g = p.add_argument_group("split (same meaning as the TF train.py)")
    g.add_argument("--gap", type=int, default=driving_data.GAP)
    g.add_argument("--n-folds", type=int, default=0, help="0 = time split (last 20%% validates); K > 1 = blocked K-fold")
    g.add_argument("--fold", type=int, default=0)
    g.add_argument("--block-size", type=int, default=driving_data.BLOCK_SIZE)
    p.add_argument("--seed", type=int, default=driving_data.SEED)
    p.add_argument("--no-amp", action="store_true", help="train in float32 instead of mixed float16")
    p.add_argument("--allow-cpu", action="store_true", help="run even if no GPU is usable (slow)")
    p.add_argument("--smoke", action="store_true",
                   help=f"quick check: random frames, 1 epoch of {SMOKE_STEPS} steps, CPU allowed")
    p.add_argument("--out-dir", default="model_training/train_steering_transformer/save")
    return p.parse_args()


def pick_device(allow_cpu):
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        cc = 10 * major + minor
        built = torch.cuda.get_arch_list()
        print(f"GPU: {torch.cuda.get_device_name()} (compute capability {major}.{minor}), "
              f"PyTorch {torch.__version__} built for {built}", flush=True)

        def num(a):
            return int("".join(ch for ch in a.split("_")[1] if ch.isdigit()))
        sm = [num(a) for a in built if a.startswith("sm_")]
        ptx = [num(a) for a in built if a.startswith("compute_")]
        if not (any(s // 10 == major and s <= cc for s in sm) or any(p <= cc for p in ptx)):
            raise SystemExit(f"This PyTorch build has no kernels for compute capability {major}.{minor} "
                             f"({torch.cuda.get_device_name()}). Install a PyTorch build that supports it.")
        return torch.device("cuda")
    if not allow_cpu:
        raise SystemExit("No usable GPU. Resubmit the job; pass --allow-cpu to run on CPU anyway (slow).")
    print("No GPU: running on CPU.", flush=True)
    return torch.device("cpu")


def load_frames(smoke):
    """(images uint8 N x 66 x 200 x 3 BGR, angles radians float32)."""
    if smoke:
        rng = np.random.default_rng(0)
        return (rng.integers(0, 256, size=(6000, 66, 200, 3), dtype=np.uint8),
                rng.normal(0, 0.3, size=6000).astype(np.float32))
    return driving_data.load_all()


def window_offsets(args):
    """Frame offsets the model sees for target frame t, oldest first. [0] for single-frame models."""
    if args.arch not in TEMPORAL_ARCHS:
        return np.array([0])
    return -args.seq_stride * np.arange(args.seq_len - 1, -1, -1)


def valid_targets(member_idx, n, offsets):
    """Frames t from member_idx whose whole window t-span .. t is inside member_idx (sorted)."""
    member = np.zeros(n, dtype=bool)
    member[member_idx] = True
    span = int(-offsets.min())
    count = np.concatenate([[0], np.cumsum(member)])
    t = member_idx[member_idx >= span]
    return t[count[t + 1] - count[t - span] == span + 1]


class Frames:
    """All frames live on the device as uint8; batches and augmentation are made there."""

    def __init__(self, images, angles, offsets, temporal, device):
        self.images = torch.from_numpy(images).to(device)
        self.angles = torch.from_numpy(angles).to(device)
        self.offsets = torch.as_tensor(offsets, device=device)
        self.temporal = temporal
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)

    def batch(self, targets, augment=False):
        """targets: frame indices (LongTensor) -> x (B, 3, 66, 200) or (B, T, 3, 66, 200), y (B,) radians."""
        x = self.images[targets[:, None] + self.offsets]          # (B, T, 66, 200, 3) uint8, BGR
        x = x.permute(0, 1, 4, 2, 3).flip(2).float().div_(255)    # (B, T, 3, 66, 200) RGB, 0..1
        y = self.angles[targets]
        if augment:
            b = len(targets)
            # Mirror half the samples left-right (the whole window together): angle changes sign
            flip = torch.rand(b, device=x.device) < 0.5
            x = torch.where(flip.view(b, 1, 1, 1, 1), x.flip(-1), x)
            y = torch.where(flip, -y, y)
            # Random brightness 60-140% per sample
            x = (x * torch.empty(b, 1, 1, 1, 1, device=x.device).uniform_(0.6, 1.4)).clamp_(0, 1)
        x = (x - self.mean) / self.std
        return (x if self.temporal else x[:, 0]), y


def param_groups(model, args):
    """No weight decay on biases, norms, position embeddings and [CLS]; the pretrained ViT backbone
    gets a smaller learning rate than its freshly initialised head."""
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        decay = p.ndim > 1 and not any(k in name for k in ("pos", "cls", "token"))
        slow = args.arch in PRETRAINED_ARCHS and not args.no_pretrained and "backbone." in name
        groups.setdefault((decay, slow), []).append(p)
    return [{"params": ps, "weight_decay": args.weight_decay if decay else 0.0,
             "lr": args.lr * (args.backbone_lr_scale if slow else 1.0)}
            for (decay, slow), ps in groups.items()]


def lr_factor(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # PyTorch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def predict(model, frames, targets, autocast, batch_size=256):
    """Predicted angles (radians) for target frames, in order."""
    model.eval()
    out = []
    for s in range(0, len(targets), batch_size):
        x, _ = frames.batch(targets[s:s + batch_size])
        with autocast():
            out.append(model(x).float())
    model.train()
    return torch.cat(out)


def bucket_table(true_deg, pred_deg):
    err, zero_err = np.abs(pred_deg - true_deg), np.abs(true_deg)
    print(f"{'real angle (deg)':<18}{'frames':>8}{'model MAE':>12}{'predict-0 MAE':>16}")
    print("-" * 54)
    by_bucket = {}
    for lo, hi, name in BUCKETS:
        m = (np.abs(true_deg) >= lo) & (np.abs(true_deg) < hi)
        if m.any():
            print(f"{name:<18}{m.sum():>8}{err[m].mean():>12.2f}{zero_err[m].mean():>16.2f}")
            by_bucket[name.split()[0]] = {"frames": int(m.sum()), "mae_deg": float(err[m].mean()),
                                          "predict0_mae_deg": float(zero_err[m].mean())}
    print("-" * 54)
    print(f"{'ALL':<18}{len(err):>8}{err.mean():>12.2f}{zero_err.mean():>16.2f}")
    print(f"\nRMSE: {np.sqrt(np.mean(err ** 2)):.2f} deg | largest error: {err.max():.1f} deg "
          f"| prediction range: {pred_deg.min():.0f} to {pred_deg.max():.0f} deg", flush=True)
    return by_bucket


def main():
    args = parse_args()
    if args.batch_size is None:
        args.batch_size = 16 if args.arch == "vit_temporal" else 64
    if args.smoke:
        args.epochs = 1
    torch.manual_seed(args.seed + args.fold)
    device = pick_device(args.allow_cpu or args.smoke)
    torch.backends.cudnn.benchmark = True
    use_amp = device.type == "cuda" and not args.no_amp

    def autocast():
        return torch.autocast("cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext()

    print("Settings:", vars(args), flush=True)

    images, angles = load_frames(args.smoke)
    n = len(images)
    train_idx, val_idx = driving_data.split_indices(n, gap=args.gap, n_folds=args.n_folds,
                                                    fold=args.fold, block_size=args.block_size)
    offsets = window_offsets(args)
    train_np, val_np = valid_targets(train_idx, n, offsets), valid_targets(val_idx, n, offsets)
    if args.smoke:  # keep the CPU check quick: score only a slice of the frames
        train_np, val_np = train_np[:SMOKE_STEPS * args.batch_size], val_np[:256]
    split_info = driving_data.describe_split(args.n_folds, args.fold, args.gap, args.block_size)
    zero_mae = float(np.mean(np.abs(angles[val_np])) * RAD_TO_DEG)
    steps = len(train_np) // args.batch_size
    if args.smoke:
        steps = min(steps, SMOKE_STEPS)
    print(f"Split: {split_info}", flush=True)
    if args.arch in TEMPORAL_ARCHS:
        print(f"Window: {len(offsets)} frames, offsets {offsets.tolist()}; frames whose window crosses a "
              f"split boundary are skipped ({len(train_idx) - len(train_np)} train, "
              f"{len(val_idx) - len(val_np)} val)", flush=True)
    print(f"train={len(train_np)} val={len(val_np)} steps/epoch={steps} "
          f"predict-0 val MAE={zero_mae:.2f} deg", flush=True)

    frames = Frames(images, angles, offsets, args.arch in TEMPORAL_ARCHS, device)
    train_t = torch.as_tensor(train_np, device=device)
    val_t = torch.as_tensor(val_np, device=device)
    val_y = frames.angles[val_t]

    model = build_model(args.arch, args.d_model, args.layers, args.heads, args.dropout, args.seq_len,
                        args.backbone, args.img_size, not args.no_pretrained).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.arch}, {n_params:,} parameters", flush=True)

    opt = torch.optim.AdamW(param_groups(model, args))
    total, warmup = args.epochs * steps, max(1, int(args.warmup_epochs * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, warmup, total))
    scaler = make_scaler(use_amp)
    os.makedirs(args.out_dir, exist_ok=True)

    best_mae, best_epoch, best_state, epoch_times = float("inf"), 0, None, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = train_t[torch.randperm(len(train_t), device=device)]
        for step in range(steps):
            x, y = frames.batch(order[step * args.batch_size:(step + 1) * args.batch_size], args.augment)
            with autocast():
                pred = model(x)
            loss = F.mse_loss(pred.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step}/{steps} train_mse={loss.item():.4f} "
                      f"lr={max(sched.get_last_lr()):.2e}", flush=True)

        err = predict(model, frames, val_t, autocast) - val_y
        val_mse = float(torch.mean(err ** 2))
        val_mae = float(torch.mean(err.abs())) * RAD_TO_DEG
        epoch_times.append(time.time() - t0)
        ckpt = {"arch": args.arch, "args": vars(args), "epoch": epoch, "model": model.state_dict()}
        torch.save(ckpt, os.path.join(args.out_dir, "last.pt"))
        note = ""
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save(ckpt, os.path.join(args.out_dir, "best.pt"))
            note = "  <-- new best, saved"
        print(f"Epoch {epoch}/{args.epochs}: val_mse={val_mse:.4f} val_MAE={val_mae:.2f} deg "
              f"({epoch_times[-1]:.0f}s){note}", flush=True)

    if best_state is None:
        raise SystemExit("Validation MAE was NaN in every epoch: training diverged (try a lower --lr).")

    # Score the best epoch in detail
    model.load_state_dict(best_state)
    true_deg = angles[val_np] * RAD_TO_DEG
    pred_deg = predict(model, frames, val_t, autocast).cpu().numpy() * RAD_TO_DEG
    print(f"\n===== BEST epoch ({best_epoch}), VALIDATION frames ({split_info})")
    by_bucket = bucket_table(true_deg, pred_deg)
    train_pred = predict(model, frames, train_t, autocast).cpu().numpy()
    train_mae = float(np.mean(np.abs(train_pred - angles[train_np])) * RAD_TO_DEG)
    ratio = train_mae / best_mae
    verdict = (f"{ratio:.0%} of validation: " +
               ("it has memorised much of the training drive" if ratio < 0.5 else
                "some memorising" if ratio < 0.8 else "close to validation, little memorising"))
    print(f"Same model on its TRAINING frames: MAE {train_mae:.2f} deg ({verdict})", flush=True)

    with open(os.path.join(args.out_dir, "val_predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "true_deg", "pred_deg"])
        for i, t, p in zip(val_np, true_deg, pred_deg):
            w.writerow([int(i), f"{t:.3f}", f"{p:.3f}"])

    result = {"arch": args.arch, "params": n_params, "split": split_info, "n_folds": args.n_folds,
              "fold": args.fold, "gap": args.gap, "block_size": args.block_size, "augment": args.augment,
              "epochs": args.epochs, "num_train": len(train_np), "num_val": len(val_np),
              "best_epoch": best_epoch, "best_val_mae_deg": best_mae, "predict0_val_mae_deg": zero_mae,
              "train_mae_deg_best_epoch": train_mae, "val_mae_by_bucket": by_bucket,
              "seconds_per_epoch": float(np.mean(epoch_times)), "settings": vars(args)}
    with open(os.path.join(args.out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nDone. Best validation MAE: {best_mae:.2f} degrees (epoch {best_epoch}); "
          f"predict-0 baseline {zero_mae:.2f}")
    print(f"Best model: {os.path.join(args.out_dir, 'best.pt')}")


if __name__ == "__main__":
    main()

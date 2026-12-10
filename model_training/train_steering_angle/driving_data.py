"""Data loading for the steering-angle model.

  * Train/validation split is by TIME, never a random shuffle. Neighbouring frames are almost
    identical, so a random split puts near-copies of validation frames into training and makes
    the score look better than it really is. Two modes (see split_indices):
      - default: first 80% of the drive = train, last 20% = validation
      - blocked k-fold (n_folds > 1): the drive is cut into contiguous blocks of frames and
        whole blocks are dealt out to the folds, so every part of the drive is validated once
  * A purge GAP: training frames closer than `gap` frames to any validation frame are dropped,
    so no near-twin of a validation frame sits right across the boundary.
  * All frames are preprocessed once and saved to a single cache file next to the dataset
    (cache_66x200.npy, ~1.8 GB). Later runs load that one file in seconds instead of
    decoding 45k JPEGs one by one, which takes about an hour on Ruche's shared storage.
  * Optional augmentation for training batches: random left-right flip (with the angle
    negated) and random brightness. Validation data is never augmented.
  * Nothing heavy happens at import time, so evaluate.py can reuse the same split.
"""
import math
import os

import cv2
import numpy as np

DATA_DIR = os.environ.get("FSD_DATA_DIR", "data/driving_dataset")
CACHE_NAME = "cache_66x200.npy"
VAL_FRACTION = 0.2
SEED = 42
GAP = 100          # frames removed from training on each side of every validation stretch
BLOCK_SIZE = 1000  # contiguous frames per block in blocked k-fold


def read_labels(data_dir=DATA_DIR):
    """Return (image_paths, angles_in_radians) in frame order, as listed in data.txt."""
    paths, angles = [], []
    with open(os.path.join(data_dir, "data.txt")) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            paths.append(os.path.join(data_dir, parts[0]))
            # The NVIDIA paper uses 1/turning-radius; the steering wheel angle is proportional
            # to it, so the wheel angle (converted to radians) is used as the target.
            angles.append(float(parts[1].split(",")[0]) * math.pi / 180)
    return paths, angles


def split_indices(n, val_fraction=VAL_FRACTION, gap=GAP, n_folds=0, fold=0, block_size=BLOCK_SIZE):
    """Frame indices (train_idx, val_idx) for a drive of n frames, both sorted.

    n_folds <= 1  ->  time split: the last `val_fraction` of the drive is validation.
    n_folds  = k  ->  blocked k-fold: frames are grouped into contiguous blocks of `block_size`;
                      block b belongs to fold (b % k), so each fold's validation set is spread
                      over the beginning, middle and end of the drive. `fold` picks which one
                      is held out (0 .. k-1).

    In both modes, training frames within `gap` frames of a validation frame are dropped.
    """
    idx = np.arange(n)
    if n_folds and n_folds > 1:
        if not 0 <= fold < n_folds:
            raise ValueError(f"fold must be in 0..{n_folds - 1}, got {fold}")
        is_val = (idx // block_size) % n_folds == fold
    else:
        is_val = idx >= int(n * (1 - val_fraction))
    if gap > 0:
        window = np.ones(2 * gap + 1, dtype=np.int32)
        near_val = np.convolve(is_val.astype(np.int32), window, mode="same") > 0
    else:
        near_val = is_val
    return idx[~near_val], idx[is_val]


def describe_split(n_folds=0, fold=0, gap=GAP, block_size=BLOCK_SIZE, val_fraction=VAL_FRACTION):
    if n_folds and n_folds > 1:
        return f"blocked {n_folds}-fold, fold {fold}, blocks of {block_size} frames, gap {gap}"
    return f"time split, last {val_fraction:.0%} = validation, gap {gap}"


def preprocess(bgr_image):
    """Keep the bottom 150 rows (the road), resize to the 200x66 network input. Returns uint8."""
    return cv2.resize(bgr_image[-150:], (200, 66))


def load_images(paths, label=""):
    """Read and preprocess every image into one uint8 array of shape (N, 66, 200, 3)."""
    images = np.empty((len(paths), 66, 200, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        if img is None:
            raise FileNotFoundError(p)
        images[i] = preprocess(img)
        if (i + 1) % 5000 == 0 or i + 1 == len(paths):
            print(f"  loaded {i + 1}/{len(paths)} {label} images", flush=True)
    return images


def load_all(data_dir=DATA_DIR):
    """All preprocessed frames (uint8, N x 66 x 200 x 3) and angles (radians), using the cache.

    The cache is rebuilt if its frame count does not match data.txt. It is written to a
    temporary name first, so a job killed half-way never leaves a broken cache behind.
    """
    paths, angles = read_labels(data_dir)
    cache = os.path.join(data_dir, CACHE_NAME)
    if os.path.exists(cache):
        images = np.load(cache)
        if len(images) == len(paths):
            print(f"Loaded {len(images)} preprocessed frames from {cache}", flush=True)
            return images, np.array(angles, dtype=np.float32)
        print(f"Cache has {len(images)} frames but data.txt lists {len(paths)}; rebuilding.", flush=True)
    print(f"Building cache: decoding {len(paths)} images once (slow the first time only)...", flush=True)
    images = load_images(paths, "all")
    tmp = cache + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, images)
    os.replace(tmp, cache)
    print(f"Saved cache to {cache}", flush=True)
    return images, np.array(angles, dtype=np.float32)


def load_split(split, data_dir=DATA_DIR, **split_kw):
    """(images uint8, angles radians, frame indices) for 'train' or 'val'.

    split_kw are passed to split_indices (gap, n_folds, fold, block_size, val_fraction),
    so evaluate.py scores exactly the frames that train.py held out.
    """
    images, angles = load_all(data_dir)
    train_idx, val_idx = split_indices(len(images), **split_kw)
    idx = train_idx if split == "train" else val_idx
    return images[idx], angles[idx], idx


class SteeringDataset:
    """Holds all frames in memory once and serves train / validation batches by index."""

    def __init__(self, data_dir=DATA_DIR, val_fraction=VAL_FRACTION, seed=SEED, augment=False,
                 gap=GAP, n_folds=0, fold=0, block_size=BLOCK_SIZE):
        self.images, angles = load_all(data_dir)
        self.angles = angles.reshape(-1, 1)
        self.train_idx, self.val_idx = split_indices(
            len(self.images), val_fraction=val_fraction, gap=gap,
            n_folds=n_folds, fold=fold, block_size=block_size)
        self.split_info = describe_split(n_folds, fold, gap, block_size, val_fraction)
        self.train_y = self.angles[self.train_idx]
        self.val_y = self.angles[self.val_idx]

        self.num_train = len(self.train_idx)
        self.num_val = len(self.val_idx)
        self.augment = augment
        self._np_rng = np.random.default_rng(seed)
        self._order = np.arange(self.num_train)
        self._pointer = 0
        self.shuffle()

    def shuffle(self):
        """Shuffle the training order (only within the training set; validation stays untouched)."""
        self._np_rng.shuffle(self._order)
        self._pointer = 0

    def train_batch(self, batch_size):
        pos = self._order[(self._pointer + np.arange(batch_size)) % self.num_train]
        self._pointer += batch_size
        x = self.images[self.train_idx[pos]].astype(np.float32) / 255.0
        y = self.train_y[pos].copy()
        if self.augment:
            # Mirror half the frames left-right: a left curve becomes a right curve,
            # so the angle changes sign. This doubles the variety of turns.
            flip = self._np_rng.random(batch_size) < 0.5
            x[flip] = x[flip][:, :, ::-1, :]
            y[flip] = -y[flip]
            # Random brightness between 60% and 140%: sun, shade, dusk.
            x *= self._np_rng.uniform(0.6, 1.4, size=(batch_size, 1, 1, 1)).astype(np.float32)
            np.clip(x, 0.0, 1.0, out=x)
        return x, y

    def val_batches(self, batch_size):
        """Yield the whole validation set in frame order, batch by batch (never augmented)."""
        for start in range(0, self.num_val, batch_size):
            ids = self.val_idx[start:start + batch_size]
            yield self.images[ids].astype(np.float32) / 255.0, self.val_y[start:start + batch_size]


if __name__ == "__main__":
    # Build (or check) the cache on its own, e.g. in a CPU-only Slurm job:
    #   python model_training/train_steering_angle/driving_data.py
    imgs, angs = load_all()
    print(f"Cache ready: {imgs.shape} {imgs.dtype}, {len(angs)} angles")

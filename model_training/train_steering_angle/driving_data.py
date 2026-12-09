"""Data loading for the steering-angle model.

  * Train/validation split is by TIME (first 80% of the drive = train, last 20% = validation)
    instead of a random shuffle. Neighbouring frames are almost identical, so a random split
    puts near-copies of validation frames into training and makes the score look better
    than it really is.
  * All frames are preprocessed once and saved to a single cache file next to the dataset
    (cache_66x200.npy, ~1.8 GB). Later runs load that one file in seconds instead of
    decoding 45k JPEGs one by one, which takes about an hour on Ruche's shared storage.
  * Optional augmentation for training batches: random left-right flip (with the angle
    negated) and random brightness. Validation data is never augmented.
  * Nothing heavy happens at import time, so evaluate.py can reuse the same split.
"""
import math
import os
import random

import cv2
import numpy as np

DATA_DIR = os.environ.get("FSD_DATA_DIR", "data/driving_dataset")
CACHE_NAME = "cache_66x200.npy"
VAL_FRACTION = 0.2
SEED = 42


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


def time_split(paths, angles, val_fraction=VAL_FRACTION):
    """First (1 - val_fraction) of the drive for training, the rest for validation."""
    n_train = int(len(paths) * (1 - val_fraction))
    return (paths[:n_train], angles[:n_train]), (paths[n_train:], angles[n_train:])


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


def load_split(split, data_dir=DATA_DIR):
    """(images uint8, angles radians) for 'train' or 'val', using the same time split."""
    images, angles = load_all(data_dir)
    n_train = int(len(images) * (1 - VAL_FRACTION))
    if split == "train":
        return images[:n_train], angles[:n_train]
    return images[n_train:], angles[n_train:]


class SteeringDataset:
    """Holds the train and validation sets in memory and serves batches."""

    def __init__(self, data_dir=DATA_DIR, val_fraction=VAL_FRACTION, seed=SEED, augment=False):
        images, angles = load_all(data_dir)
        n_train = int(len(images) * (1 - val_fraction))
        self.train_x, self.val_x = images[:n_train], images[n_train:]
        self.train_y = angles[:n_train].reshape(-1, 1)
        self.val_y = angles[n_train:].reshape(-1, 1)

        self.num_train = len(self.train_x)
        self.num_val = len(self.val_x)
        self.augment = augment
        self._rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)
        self._order = list(range(self.num_train))
        self._pointer = 0
        self.shuffle()

    def shuffle(self):
        """Shuffle the training order (only within the training set; validation stays untouched)."""
        self._rng.shuffle(self._order)
        self._pointer = 0

    def train_batch(self, batch_size):
        idx = [self._order[(self._pointer + i) % self.num_train] for i in range(batch_size)]
        self._pointer += batch_size
        x = self.train_x[idx].astype(np.float32) / 255.0
        y = self.train_y[idx].copy()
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
        """Yield the whole validation set in order, batch by batch (never augmented)."""
        for start in range(0, self.num_val, batch_size):
            end = start + batch_size
            yield self.val_x[start:end].astype(np.float32) / 255.0, self.val_y[start:end]


if __name__ == "__main__":
    # Build (or check) the cache on its own, e.g. in a CPU-only Slurm job:
    #   python model_training/train_steering_angle/driving_data.py
    imgs, angs = load_all()
    print(f"Cache ready: {imgs.shape} {imgs.dtype}, {len(angs)} angles")

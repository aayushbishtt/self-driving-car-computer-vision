"""Data loading for the steering-angle model.

Changes from the original version:
  * Train/validation split is by TIME (first 80% of the drive = train, last 20% = validation)
    instead of a random shuffle. Neighbouring frames are almost identical, so a random split
    puts near-copies of validation frames into training and makes the score look better
    than it really is.
  * Images are loaded once into RAM (as uint8, ~1.8 GB for the whole dataset) instead of
    being read from disk for every batch. This keeps the GPU busy instead of waiting on disk.
  * Nothing heavy happens at import time, so evaluate.py can reuse the same split.
"""
import math
import os
import random

import cv2
import numpy as np

DATA_DIR = os.environ.get("FSD_DATA_DIR", "data/driving_dataset")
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
            angles.append(float(parts[1]) * math.pi / 180)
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


class SteeringDataset:
    """Holds the train and validation sets in memory and serves batches."""

    def __init__(self, data_dir=DATA_DIR, val_fraction=VAL_FRACTION, seed=SEED):
        paths, angles = read_labels(data_dir)
        (train_p, train_y), (val_p, val_y) = time_split(paths, angles, val_fraction)

        print(f"Loading {len(train_p)} train + {len(val_p)} validation images into memory...", flush=True)
        self.train_x = load_images(train_p, "train")
        self.train_y = np.array(train_y, dtype=np.float32).reshape(-1, 1)
        self.val_x = load_images(val_p, "validation")
        self.val_y = np.array(val_y, dtype=np.float32).reshape(-1, 1)

        self.num_train = len(self.train_x)
        self.num_val = len(self.val_x)
        self._rng = random.Random(seed)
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
        return self.train_x[idx] / 255.0, self.train_y[idx]

    def val_batches(self, batch_size):
        """Yield the whole validation set in order, batch by batch."""
        for start in range(0, self.num_val, batch_size):
            end = start + batch_size
            yield self.val_x[start:end] / 255.0, self.val_y[start:end]

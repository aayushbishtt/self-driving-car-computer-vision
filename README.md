# FSD Capstone: Camera-Only Steering with PilotNet + YOLO11 Perception

> One dashcam frame in, one steering-wheel angle out.
> A 1.6-million-parameter CNN learns to imitate a human driver from 45,406 labelled frames, while two YOLO11 segmentation models draw lanes and road objects on the same video.

## Demo

https://github.com/user-attachments/assets/2a5f0463-094e-420a-b5d4-3dc7047b7858



<sub>Full 3-minute run played at **3× speed**, recorded on a MacBook Air (Apple Silicon) replaying recorded dashcam frames. Windows: dashcam view, predicted steering wheel, lane + object overlay. Also available as [`assets/demo_3x.mp4`](assets/demo_3x.mp4).</sub>

---

## Table of contents

- [Demo](#demo)
- [What this project does](#what-this-project-does)
- [Architecture](#architecture)
- [The steering model](#the-steering-model)
- [The perception models](#the-perception-models)
- [Results](#results)
- [Project structure](#project-structure)
- [Quick start (run the demo)](#quick-start-run-the-demo)
- [Training from scratch](#training-from-scratch)
- [Compute and storage requirements](#compute-and-storage-requirements)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Credits](#credits)

---

## What this project does

This is an **end-to-end (behavioural cloning)** self-driving prototype:

1. **Steering:** a convolutional network based on NVIDIA's *PilotNet* looks at the bottom part of each dashcam frame and predicts the steering-wheel angle a human would have used. It is trained only on *(image, angle)* pairs. Nobody tells it what a lane or a curve is.
2. **Perception:** two YOLO11 instance-segmentation models run on the same frame:
   - a **fine-tuned YOLO11m-seg** that segments lane markings (`lane1`, `lane2`)
   - a **pre-trained YOLO11s-seg** that detects and outlines the 80 COCO object classes (cars, people, bicycles, traffic lights, …)

The three models run in parallel threads and are shown live in three windows.

> **Important:** the perception branch is currently a **visual demo only**. The steering angle comes purely from the CNN; it does not read the YOLO detections. See [Limitations](#limitations).

## Architecture

```mermaid
flowchart LR
    F["Dashcam frame<br/>455×256 BGR"] -->|"crop bottom 150 rows,<br/>resize"| I["Network input<br/>200×66×3, ÷255"]
    I --> C["PilotNet CNN<br/>5 conv + 5 dense"]
    C -->|"2·atan(z)"| A["Steering angle<br/>radians → degrees"]
    A -->|every frame| S["Smoother<br/>2/3-power step"]
    S --> W["Steering-wheel window"]

    F -->|"letterbox to 640"| L["YOLO11m-seg (fine-tuned)<br/>lane1, lane2 masks"]
    F -->|"letterbox to 640"| O["YOLO11s-seg (COCO)<br/>80 object classes"]
    L --> V["Overlay window<br/>masks, boxes, labels"]
    O --> V

    V -.-x|"not connected:<br/>steering never reads the masks"| A

    style C fill:#fdf1cc,stroke:#c98a00,stroke-width:2px
```

### End-to-end vs. modular

| | Classic modular stack | End-to-end (this project) |
|---|---|---|
| Labels needed | Lanes, objects, poses for each module | One steering angle per frame |
| Debugging | Inspect each stage | Black box; needs saliency tools |
| Typical failure | Errors cascade down the chain | Unexpected behaviour on unseen scenes |

## The steering model

**Preprocessing**: keep the bottom 150 rows (the sky and treetops carry no steering information), resize 455×150 → 200×66 (same scale on both axes, so lane angles are preserved), and scale pixels to 0–1.

**Network (PilotNet)**

| Layer | Kernel / stride | Output shape | Parameters |
|---|---|---|---:|
| Input | — | 66 × 200 × 3 | — |
| Conv1 + ReLU | 5×5, stride 2 | 31 × 98 × 24 | 1,824 |
| Conv2 + ReLU | 5×5, stride 2 | 14 × 47 × 36 | 21,636 |
| Conv3 + ReLU | 5×5, stride 2 | 5 × 22 × 48 | 43,248 |
| Conv4 + ReLU | 3×3, stride 1 | 3 × 20 × 64 | 27,712 |
| Conv5 + ReLU | 3×3, stride 1 | 1 × 18 × 64 | 36,928 |
| Flatten | — | 1,152 | — |
| FC1 + dropout | — | 1,164 | 1,342,092 |
| FC2 + dropout | — | 100 | 116,500 |
| FC3 + dropout | — | 50 | 5,050 |
| FC4 + dropout | — | 10 | 510 |
| Output | `2·atan(z)` | 1 (radians) | 11 |
| **Total** | | | **1,595,511** |

- About 84% of the weights sit in FC1; the conv layers hold only 8%.
- About **28 million multiply-accumulates per frame**, which is cheap enough to run in real time on a laptop CPU.
- Output `2·atan(z)` limits predictions to ±180°.

**Training**: MSE loss (radians) + L2 regularisation (0.001), Adam (lr 1e-4), batch size 100, dropout keep-prob 0.8, 30 epochs (≈ 10,900 steps). The best checkpoint is saved by validation loss.

**Data**: 45,406 frames (455×256 JPEG) from one human driver, each with a steering-wheel angle in `data.txt`. Positive = right. The labels are heavily skewed towards driving straight: 59% of frames are within ±10°.

**Train/validation split**: never a random shuffle. Neighbouring frames are near-duplicates, so a random split leaks almost every validation frame into training (the original code did this; see [Results](#results)). Two leak-free options:

- **Time split (default):** the last 20% of the drive (frames 36,324–45,405) validates. The 100 training frames just before the boundary are dropped (a *purge gap*), so no near-twin of a validation frame sits across the cut.
- **Blocked 5-fold cross-validation:** the drive is cut into contiguous blocks of 1,000 frames and whole blocks are dealt out to 5 folds (block *b* → fold *b* mod 5), with the same 100-frame gap at every block edge. Every part of the drive is validated exactly once, so the score no longer depends on whether the last 20% happens to be easy (it is: more straight road, no sharp right turns). The model is not forecasting, it maps one frame to that frame's angle, so the leak comes from near-duplicate neighbours rather than from the direction of time. That is why blocks with gaps are used instead of forward-chaining `TimeSeriesSplit`.

**Augmentation** (`--augment`): random left-right flips with the angle negated, and random brightness (60–140%). Validation frames are never augmented.

## The perception models

| | Lane model | Object model |
|---|---|---|
| Weights | YOLO11m-seg, fine-tuned | YOLO11s-seg, as released by Ultralytics |
| Classes | `lane1`, `lane2` | 80 COCO classes |
| Size | 22.3 M params, 123 GFLOPs | `yolo11s-seg.pt`, 20.7 MB |
| Training | 20 epochs, 640 px, Google Colab T4, Roboflow lane dataset | Pre-trained |
| Mask mAP50 | 0.993 | not measured |
| Mask mAP50-95 | 0.956 | not measured |

Lane metrics come from the notebook's final validation (85 images, 170 lane instances) drawn from the same Roboflow source as training, so they are optimistic for this project's own dashcam footage. Confidence threshold for display is 0.5.

## Results

Steering error is reported as mean absolute error (MAE) in degrees of steering-wheel angle on the validation drive.

| Model | Validation MAE | Notes |
|---|---:|---|
| Always predict 0° (baseline) | 12.86° | The score of a useless model |
| Saved checkpoint (`saved_models/regression_model`) | 3.59° (RMSE 5.62°, worst miss 135.4°) | **Optimistic**: trained on a random 80% split that overlapped most of this validation set |
| Retrained, time split + 100-frame gap | *TBD* | The first honest number; to be added |
| Blocked 5-fold CV (mean ± std) | see below | PilotNet re-implemented in PyTorch: **10.99° ± 3.47°**; best model (pretrained ViT + 4 frames of history): **6.79° ± 2.15°** |

These are **open-loop** scores: the model is graded on recorded frames, not by driving a car. See [Limitations](#limitations).

### Transformers vs. PilotNet (PyTorch, blocked 5-fold cross-validation)

All models below were trained by the same PyTorch script (`model_training/train_steering_transformer/`): AdamW, warm-up + cosine schedule, 30 epochs, mixed precision, no augmentation. Only the architecture changes. Each fold holds out a different fifth of the drive, so the table compares models **on the same stretch of road**.

| Fold | Predict 0° | PilotNet | Hybrid CNN + transformer | Temporal (8 frames) | **ViT (DeiT-Tiny, pretrained)** |
|---|---:|---:|---:|---:|---:|
| 0 | 19.97 | 15.33 | 15.85 | 13.38 | **10.70** |
| 1 | 14.98 | 10.91 | 10.75 | 9.44 | **7.61** |
| 2 | 11.48 | 7.07 | 8.19 | 6.85 | **5.88** |
| 3 | 11.21 | 8.17 | 7.66 | 8.02 | **4.50** |
| 4 | 18.46 | 13.45 | 14.11 | 11.90 | **10.56** |
| **Mean MAE** | 15.22° | 10.99° | 11.31° | 9.92° | **7.85°** |
| Error removed vs. predict 0° | – | 28% | 26% | 35% | **48%** |
| Parameters | – | 1.6 M | 0.9 M | 1.1 M | 5.5 M |

- **Pretraining is what helps.** The ImageNet-pretrained ViT beats PilotNet on every fold (29% lower error on average). The hybrid model also uses attention but learns from scratch, and it only ties PilotNet, though with 45% fewer parameters.
- **Temporal context helps too.** Seeing the last ~0.7 s of video beats single-frame PilotNet on all 5 folds (−1.1° on average).
- **Every model memorises the single training drive** (PilotNet fold 0: 2.1° on training frames vs. 15.3° on validation frames).
- **Caveats:** one training run per fold. The best epoch is chosen on the validation frames. The ViT has no ±180° output cap, unlike PilotNet.
- **Hardware:** 1× V100 (Ruche `gpu` partition). One fold takes ≈ 5 min for PilotNet and ≈ 13 min for the ViT.

#### Follow-ups: augmentation, a bigger backbone, and history for the ViT

Same recipe, but with flip + brightness augmentation and 15 epochs. Each model changes one thing compared with the first column.

| Fold | ViT + aug | DINOv2-S + aug | **ViT + 4 frames of history + aug** |
|---|---:|---:|---:|
| 0 | 11.01 | 10.55 | **9.26** |
| 1 | 7.94 | 7.73 | **6.82** |
| 2 | 5.97 | 5.45 | **5.02** |
| 3 | 5.20 | 5.02 | **4.30** |
| 4 | 10.23 | 10.10 | **8.55** |
| **Mean MAE** | 8.07° | 7.77° | **6.79°** |
| Error removed vs. predict 0° | 47% | 49% | **55%** |
| Parameters | 5.5 M | 21.6 M | 6.3 M |
| V100 time per fold | ≈ 5 min | ≈ 17 min | ≈ 33 min |

- **History on top of pretraining gives the best model.** The DeiT-Tiny ViT encodes each of 4 frames taken 7 frames apart (the last ~0.7 s), and a small transformer combines them. It beats the single-frame ViT on all 5 folds (−1.28° on average, −1.7° on the hardest folds 0 and 4) and is 38% below PilotNet.
- **Augmentation did not help** (8.07° vs 7.85° without it). The validation folds are different road, and flips and brightness changes don't create new scenes.
- **A 4× larger backbone barely helped.** DINOv2-S beats the augmented DeiT-Tiny by 0.3° and only ties the plain one, at 2.5× the GPU time per epoch.
- **Caveats:** one run per fold. The history model can't score the first ~21 frames after each block boundary, so it is graded on a slightly smaller set (fold 0: predict-0° gives 20.00° on its frames vs. 19.97°). Every model still memorises the training drive (history model: 1.6–2.8° on training frames).

## Project structure

```
.
├── model_training/
│   ├── train_steering_angle/
│   │   ├── model.py          # PilotNet graph (TF1-style via tf.compat.v1)
│   │   ├── driving_data.py   # loads data.txt, image cache, time split / blocked K-fold with gap, augmentation
│   │   ├── train.py          # training loop, best-checkpoint saving, TensorBoard logs, result.json
│   │   ├── evaluate.py       # MAE per turn bucket vs. the predict-0° baseline
│   │   └── summarize_cv.py   # mean ± std over cross-validation folds
│   ├── train_steering_transformer/   # PyTorch: PilotNet control + transformer models
│   │   ├── transformer_models.py     # pilotnet, hybrid, temporal, vit, vit_temporal
│   │   ├── train.py                  # shared trainer (same splits as above), result.json per fold
│   │   └── benchmark.py              # parameters, FLOPs and ms per frame on this machine
│   └── train_lame_detection/ # Colab notebook that fine-tuned the YOLO11 lane model
├── src/
│   ├── models/model.py
│   └── inference/
│       ├── run_fsd_inference.py               # full demo: steering + both YOLO models
│       ├── run_steering_angle_prediciton.py   # steering-wheel replay only
│       └── run_segmentation_obj_det.py        # YOLO overlay only
├── saved_models/             # steering checkpoint
├── scripts/
│   ├── build_cache.slurm         # CPU job: preprocess all frames into one cache file
│   ├── train_steering.slurm      # GPU job: time-split training + evaluation (1× A100)
│   ├── train_steering_cv.slurm   # GPU job array: blocked 5-fold cross-validation
│   └── train_transformer_cv.slurm # GPU job array: 5-fold CV of one PyTorch model (--arch)
└── requirements.txt
```

## Quick start (run the demo)

Tested with **Python 3.11**, TensorFlow 2.20, OpenCV and Ultralytics 8.4 on macOS (Apple Silicon).

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# run from the project root, as a module (needed for the package imports)
python -m src.inference.run_fsd_inference
```

You also need:
- the **driving dataset** (JPEG frames + `data.txt`) at the path set in `driving_data.py` / the inference script
- the **steering checkpoint** in `saved_models/`
- the **YOLO weights**: the fine-tuned lane model and `yolo11s-seg.pt` (Ultralytics downloads it automatically the first time)

Run a single part:

```bash
python -m src.inference.run_steering_angle_prediciton   # steering wheel only
python -m src.inference.run_segmentation_obj_det        # lanes + objects only
```

## Training from scratch

```bash
# local
python model_training/train_steering_angle/train.py --epochs 30
python model_training/train_steering_angle/evaluate.py \
    --checkpoint model_training/train_steering_angle/save/best/model.ckpt
tensorboard --logdir model_training/train_steering_angle/logs

# on a Slurm cluster (used here: Ruche, Paris-Saclay mesocentre)
sbatch scripts/build_cache.slurm            # once: decode all JPEGs into one 1.8 GB cache (CPU node)
sbatch scripts/train_steering.slurm         # time split; add --augment for flips + brightness
squeue -u $USER
tail -f logs/fsd-steering-<jobid>.out

# blocked 5-fold cross-validation: a Slurm job array, one A100 per fold
sbatch scripts/train_steering_cv.slurm --augment
tail -f logs/fsd-cv-<jobid>_0.out
python model_training/train_steering_angle/summarize_cv.py runs/cv_<jobid>
```

**PyTorch models** (`pilotnet`, `hybrid`, `temporal`, `vit`, `vit_temporal`):

```bash
# check that everything runs: random frames, CPU, about a minute
python model_training/train_steering_transformer/train.py --arch temporal --smoke

# blocked 5-fold CV of one model on Slurm (the vit models need `pip install timm` and pretrained
# weights downloaded once on a node with internet access)
sbatch --job-name=cv-vit scripts/train_transformer_cv.slurm --arch vit
python model_training/train_steering_angle/summarize_cv.py runs/cv-vit_<jobid>

# size and speed of every model on this machine (random weights, no dataset needed)
python model_training/train_steering_transformer/benchmark.py
```

Split options for `train.py` and `evaluate.py` (use the same values in both): `--gap` (default 100 frames), `--n-folds` (0 = time split), `--fold`, `--block-size` (default 1,000 frames). Each run writes `result.json` with its best validation MAE and the predict-0° baseline.

The lane model is fine-tuned in the Colab notebook under `model_training/train_lame_detection/`.

## Compute and storage requirements

The demo runs on a laptop. Training, and especially turning this into a full-fledged prototype, needs considerably more.

### What this project used

| Task | Hardware | Notes |
|---|---|---|
| Steering training | 1× NVIDIA A100, 8 CPU cores, 32 GB RAM (Ruche HPC, Slurm) | About 1 hour for 30 epochs; 4 h job limit |
| Lane-model fine-tuning | Google Colab, 1× T4 | 20 epochs at 640 px |
| Demo / inference | MacBook Air, Apple Silicon | Replays recorded frames; three models in parallel threads |

### Why a laptop is not enough for training

- **RAM:** the training script holds every preprocessed frame in memory: 45,406 × 66 × 200 × 3 bytes ≈ **1.8 GB** as uint8, more as float32 batches, on top of TensorFlow itself. 16 GB is comfortable; 8 GB is tight.
- **GPU:** ~10,900 training steps over 1.6 M parameters, plus a full validation pass every epoch. Hours on a GPU become a day or more on a laptop CPU. Fine-tuning YOLO11m-seg (123 GFLOPs per 640 px image) effectively needs a CUDA GPU.
- **Storage:** the raw JPEG dataset (~2.3 GB) plus its preprocessed cache (~1.8 GB), checkpoints (the steering checkpoint alone is ~19 MB because Adam stores two extra copies of every weight), YOLO weights, TensorBoard logs and experiment runs. Plan for **10–20 GB** free.

### Real-time inference limits

The steering CNN is tiny (~28 M MACs per frame). The bottleneck is **YOLO11m-seg** (123 GFLOPs per frame) running next to YOLO11s-seg. On a laptop CPU or Apple GPU, the full pipeline runs below camera frame rate. For real-time use:

- a CUDA GPU (desktop RTX-class) or an embedded board such as **NVIDIA Jetson Orin**
- export to **ONNX / TensorRT**, FP16 or INT8
- or a lighter lane model (YOLO11n/s-seg)

### For a full-fledged prototype

| Goal | Additional requirement |
|---|---|
| **Closed-loop testing** in a simulator such as [CARLA](https://carla.org/) | Linux or Windows (CARLA does not run on macOS). Packaged UE4 build: dedicated GPU around an RTX 2070 with ≥ 8 GB VRAM, ~20 GB disk. UE5 build: RTX 3000-series with ≥ 16 GB VRAM, ~130 GB disk. A second GPU for the ML models is recommended. |
| **Collision avoidance** (braking on detected obstacles) | Speed and brake labels (not in the current dataset), object tracking, distance estimation (depth model, stereo camera, radar or lidar) |
| **More robust steering** | More driving data from different drivers, roads, weather and lighting; left/right cameras for recovery training; GPU hours for augmentation and larger backbones |
| **On-vehicle deployment** | Embedded GPU (e.g. Jetson Orin), automotive camera, vehicle interface (CAN bus), and a safety driver / closed test track |

## Limitations

- **No collision avoidance.** The CNN outputs only a steering angle: no brake or throttle. YOLO detections are displayed but never used for control. If a pedestrian appeared, the overlay would outline them, but the car would not react.
- **Open-loop evaluation only.** Scores replay recorded frames. In a real car, small steering errors shift the car and the next frame looks unlike anything in the training data, so errors can compound.
- **Leaky original score.** The 3.59° MAE comes from a checkpoint trained on a random split. Honest blocked cross-validation gives 10.99° for PilotNet and 6.79° for the best model (see [Results](#results)). The demo still uses the original checkpoint.
- **No separate test set.** The best epoch is chosen on the validation frames, so validation scores are slightly optimistic.
- **Skewed data.** Most frames are near 0°, so plain MSE training biases the model towards driving straight and under-steering in curves.
- **Output range.** `2·atan(z)` caps predictions at ±180°, but 219 training labels exceed that (up to 501.8°).
- **Single driver, single camera.** The lane model is trained on a different camera and roads (Roboflow), so its reported mAP is optimistic for this footage.

## Roadmap

- [x] Honest evaluation: time-based split, best-checkpoint saving, bucketed MAE with a predict-0° baseline
- [x] Purge gap at split boundaries and blocked K-fold cross-validation (Slurm job array)
- [x] Flip augmentation (mirror frame, negate angle) and random brightness
- [ ] Retrain with the time split and with 5-fold CV; record the baselines
- [ ] Fix small bugs (smoother NaN when prediction equals current angle, overlay self-blend, setup entry points)
- [ ] Shadow / shift augmentation, YUV input
- [ ] Rebalance turning frames
- [ ] Wider output range or linear head; Huber loss
- [x] PyTorch trainer with LR schedule and mixed precision; PilotNet re-implemented as a control
- [x] Pre-trained backbone: ViT (DeiT-Tiny), 29% lower CV error than PilotNet
- [x] Temporal context: transformer over the last 8 frames, beats PilotNet on all 5 folds
- [x] Augmented ViT, pretrained ViT + temporal context, larger backbone (DINOv2-S): ViT + 4 frames of history is best (6.79°)
- [ ] Side-by-side comparison video on held-out frames (actual vs. PilotNet vs. best model)
- [ ] Switch the demo to the best PyTorch model
- [ ] Saliency maps (VisualBackProp / Grad-CAM)
- [ ] Connect perception to control: lane-centre offset and obstacle-based braking
- [ ] Closed-loop test in CARLA
- [ ] ONNX / TensorRT export and FPS benchmark

## Credits

- M. Bojarski et al., NVIDIA, [*End to End Learning for Self-Driving Cars*](https://arxiv.org/abs/1604.07316) (2016): the PilotNet architecture.
- Sully Chen, *Autopilot-TensorFlow*: the original codebase, dataset format, `2·atan` output and wheel smoother this project builds on.
- [Ultralytics YOLO11](https://docs.ultralytics.com/): detection and segmentation models.
- Roboflow: lane segmentation dataset used for fine-tuning.

## Author

**Aayush Bisht**, MSc in Artificial Intelligence, CentraleSupélec
Portfolio: [aayushbishtt.github.io](https://aayushbishtt.github.io/)

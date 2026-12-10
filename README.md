# Histopathology OOD Classification — Solution Guide

## The Core Problem

The training data comes from 3 hospital centers, but validation and test data come from *different* centers. Different staining procedures, equipment, and conditions create a **distribution shift** that hurts naive classifiers.

## Strategy Overview

### Why the baseline struggles
The baseline extracts DINOv2 features and trains a single linear layer. While DINOv2 features are already somewhat domain-invariant (trained on massive data), the linear head overfits to center-specific color/stain patterns.

### How we fix it (in order of impact)

| Technique | Why it helps |
|---|---|
| **Aggressive color jitter** | Simulates staining variability during training, forcing the model to ignore color-specific features |
| **Stain normalization** | Standardizes each image's channel statistics to a reference, reducing center-to-center appearance gap |
| **DINOv2-Base** (vitb14 vs vits14) | Larger model = richer, more transferable features |
| **MLP head with dropout** | More expressive than linear, dropout prevents overfitting to domain-specific patterns |
| **Multi-pass augmented precomputation** | Creates 3× training data with different augmentations for better coverage |
| **Test-time augmentation (TTA)** | Averages predictions over multiple augmented views for more robust inference |
| **Label smoothing** | Prevents overconfident predictions, improving OOD calibration |
| **Cosine LR schedule** | Smoother convergence than fixed LR |
| **Sklearn ensemble** (alternative) | LogReg + SVM + XGBoost on DINOv2 features — tree/linear models are naturally more robust to feature drift |

## Files

- **`solution.py`** — Main solution: DINOv2-Base + stain norm + augmentations + MLP + TTA
- **`solution_ensemble.py`** — Alternative: DINOv2-Base + stain norm + sklearn ensemble (LogReg, SVM, XGBoost)

## How to Run

### Prerequisites
```bash
pip install torch torchvision h5py torchmetrics pandas numpy tqdm
pip install xgboost scikit-learn  # for ensemble approach
```

### Main solution
```bash
# Place train.h5, val.h5, test.h5 in the same directory
python solution.py --tta 10 --epochs 50
```

### Ensemble solution
```bash
python solution_ensemble.py
```

### Best strategy: combine both
Run both scripts, then average the predictions:
```python
import pandas as pd
s1 = pd.read_csv("submission.csv", index_col="ID")
s2 = pd.read_csv("submission_ensemble.csv", index_col="ID")
combined = ((s1["Pred"] + s2["Pred"]) / 2 > 0.5).astype(int)
combined.to_frame("Pred").to_csv("submission_final.csv")
```

## Tips for Further Improvement

1. **Try `dinov2_vitl14`** (ViT-Large) if you have enough GPU memory — even better features
2. **Fine-tune last few layers** of DINOv2 with a very low learning rate (1e-5)
3. **Domain adversarial training**: Add a domain classifier head and reverse its gradients to learn domain-invariant features
4. **Histogram matching**: Match color histograms of test images to training distribution
5. **Mix centers during validation**: Use a small portion of val data for calibration

#!/bin/bash
# Slurm job: score the trained steering model on BOTH parts of the drive, to tell
# memorising (good on train, bad on val) from not learning at all (bad on both).
# Submit from the project root:   sbatch scripts/diagnose_steering.slurm
#SBATCH --job-name=fsd-diagnose
#SBATCH --partition=gpua100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"

source /gpfs/softs/languages/anaconda3/2024.06/etc/profile.d/conda.sh
conda activate "$WORKDIR/envs/fsd"
cd "$SLURM_SUBMIT_DIR"

CKPT_DIR=model_training/train_steering_angle/save
EVAL=model_training/train_steering_angle/evaluate.py

echo "===== LAST epoch, TRAIN frames"
python -u "$EVAL" --split train --checkpoint "$CKPT_DIR/model.ckpt"
echo "===== LAST epoch, VALIDATION frames"
python -u "$EVAL" --split val --checkpoint "$CKPT_DIR/model.ckpt"
echo "===== BEST epoch, TRAIN frames"
python -u "$EVAL" --split train --checkpoint "$CKPT_DIR/best/model.ckpt"

echo "Finished $(date)"

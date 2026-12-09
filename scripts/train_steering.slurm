#!/bin/bash
# Slurm job: retrain the steering-angle CNN on one GPU of Ruche, then score it.
# Submit from the project root:   sbatch scripts/train_steering.slurm
#
# Lines starting with "#SBATCH" are instructions to Slurm (they look like comments to bash).
#SBATCH --job-name=fsd-steering          # name shown in squeue
#SBATCH --partition=gpua100              # queue with NVIDIA A100 GPUs (max 24 h)
#SBATCH --gres=gpu:1                     # ask for 1 GPU
#SBATCH --cpus-per-task=8                # CPU cores (image loading, data handling)
#SBATCH --mem=32G                        # RAM: dataset in memory is ~2 GB, plus TensorFlow
#SBATCH --time=04:00:00                  # hard time limit (hh:mm:ss); the job is killed after this
#SBATCH --output=logs/%x-%j.out          # log file: %x = job name, %j = job id

set -euo pipefail                         # stop at the first error instead of carrying on

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi                                # show which GPU we got

# Activate the Python environment created on the login node
source /gpfs/softs/languages/anaconda3/2024.06/etc/profile.d/conda.sh
conda activate "$WORKDIR/envs/fsd"

cd "$SLURM_SUBMIT_DIR"                    # the folder you ran sbatch from (project root)

python -u model_training/train_steering_angle/train.py --epochs 30

python -u model_training/train_steering_angle/evaluate.py \
    --checkpoint model_training/train_steering_angle/save/best/model.ckpt \
    --csv logs/val_predictions_${SLURM_JOB_ID}.csv

echo "Finished $(date)"

#!/bin/bash
# Slurm job: retrain the steering-angle CNN on one GPU of Ruche, then score it.
# Submit from the project root:   sbatch scripts/train_steering.slurm
# Extra arguments go to train.py, e.g.:   sbatch scripts/train_steering.slurm --augment
# Each job writes to its own folder, runs/<job id>/, so runs never overwrite each other.
#
# Lines starting with "#SBATCH" are instructions to Slurm (they look like comments to bash).
#SBATCH --job-name=fsd-steering          # name shown in squeue
#SBATCH --partition=gpu                  # standard GPU queue (older GPUs than gpua100, max 24 h)
#SBATCH --gres=gpu:1                     # ask for 1 GPU
#SBATCH --cpus-per-task=8                # CPU cores (image loading, data handling)
#SBATCH --mem=32G                        # RAM: dataset in memory is ~2 GB, plus TensorFlow
#SBATCH --time=24:00:00                  # hard time limit (hh:mm:ss); gpu maximum is 24 h
#SBATCH --output=logs/%x-%j.out          # log file: %x = job name, %j = job id

set -euo pipefail                         # stop at the first error instead of carrying on

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi                                # show which GPU we got

# Activate the Python environment created on the login node
source /gpfs/softs/languages/anaconda3/2024.06/etc/profile.d/conda.sh
conda activate "$WORKDIR/envs/fsd"

cd "$SLURM_SUBMIT_DIR"                    # the folder you ran sbatch from (project root)

RUN=runs/$SLURM_JOB_ID
python -u model_training/train_steering_angle/train.py --epochs 30 \
    --out-dir "$RUN/save" --log-dir "$RUN/logs" "$@"

echo "===== BEST epoch, VALIDATION frames"
python -u model_training/train_steering_angle/evaluate.py \
    --checkpoint "$RUN/save/best/model.ckpt" --csv "$RUN/val_predictions.csv"
echo "===== LAST epoch, TRAIN frames"
python -u model_training/train_steering_angle/evaluate.py --split train \
    --checkpoint "$RUN/save/model.ckpt"

echo "Finished $(date)"

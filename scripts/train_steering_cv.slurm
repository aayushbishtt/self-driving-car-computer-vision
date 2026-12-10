#!/bin/bash
# Slurm job ARRAY: blocked 5-fold cross-validation of the steering CNN on Ruche.
# Each array task trains one fold on its own A100; Slurm runs them in parallel when GPUs are free.
#
# Submit from the project root:   sbatch scripts/train_steering_cv.slurm
# Extra arguments go to train.py:  sbatch scripts/train_steering_cv.slurm --augment
# When all 5 tasks are done:       python model_training/train_steering_angle/summarize_cv.py runs/cv_<job id>
#
# The number of folds below (N_FOLDS) must match the --array range (0 .. N_FOLDS-1).
#SBATCH --job-name=fsd-cv
#SBATCH --partition=gpua100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-4                       # 5 tasks: fold 0, 1, 2, 3, 4
#SBATCH --output=logs/%x-%A_%a.out        # %A = array job id, %a = fold number

set -euo pipefail

N_FOLDS=5
FOLD=$SLURM_ARRAY_TASK_ID
echo "Job $SLURM_ARRAY_JOB_ID fold $FOLD/$N_FOLDS on $(hostname), started $(date)"
nvidia-smi

source /gpfs/softs/languages/anaconda3/2024.06/etc/profile.d/conda.sh
conda activate "$WORKDIR/envs/fsd"
cd "$SLURM_SUBMIT_DIR"

RUN=runs/cv_$SLURM_ARRAY_JOB_ID/fold$FOLD
SPLIT="--n-folds $N_FOLDS --fold $FOLD"

python -u model_training/train_steering_angle/train.py --epochs 30 $SPLIT \
    --out-dir "$RUN/save" --log-dir "$RUN/logs" "$@"

echo "===== BEST epoch, VALIDATION frames of fold $FOLD"
python -u model_training/train_steering_angle/evaluate.py $SPLIT \
    --checkpoint "$RUN/save/best/model.ckpt" --csv "$RUN/val_predictions.csv"

echo "Finished $(date)"

#!/bin/bash
# Slurm job ARRAY: blocked 5-fold cross-validation of one PyTorch steering model on Ruche.
# Pick the model with --arch (pilotnet | hybrid | temporal | vit | vit_temporal); other arguments go to train.py.
#
# Submit from the project root, one array per model. --job-name also names the run folder:
#   sbatch --job-name=cv-pilotnet scripts/train_transformer_cv.slurm --arch pilotnet
#   sbatch --job-name=cv-hybrid   scripts/train_transformer_cv.slurm --arch hybrid
#   sbatch --job-name=cv-temporal scripts/train_transformer_cv.slurm --arch temporal
#   sbatch --job-name=cv-vit      scripts/train_transformer_cv.slurm --arch vit
# When all 5 tasks of a job are done:
#   python model_training/train_steering_angle/summarize_cv.py runs/cv-vit_<job id>
#
# These models should train in well under an hour, so each task asks for 4 h instead of 24 h:
# short jobs usually get a GPU sooner, because Slurm can fit them into gaps between longer jobs.
#SBATCH --job-name=fsd-tf-cv
#SBATCH --partition=gpu                   # standard GPU queue, not gpua100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4                 # batches are made on the GPU, few CPU cores needed
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-4                       # 5 tasks: fold 0, 1, 2, 3, 4
#SBATCH --output=logs/%x-%A_%a.out        # %x = job name, %A = array job id, %a = fold number

set -euo pipefail

N_FOLDS=5
FOLD=$SLURM_ARRAY_TASK_ID
echo "Job $SLURM_ARRAY_JOB_ID ($SLURM_JOB_NAME) fold $FOLD/$N_FOLDS on $(hostname), started $(date)"
nvidia-smi

source /gpfs/softs/languages/anaconda3/2024.06/etc/profile.d/conda.sh
conda activate "$WORKDIR/envs/fsd-torch"   # PyTorch env, kept apart from the TensorFlow one (fsd)
cd "$SLURM_SUBMIT_DIR"

# Pretrained ViT weights are downloaded once on the login node into this folder;
# offline mode makes the job read them from there instead of trying the internet.
export HF_HOME="$WORKDIR/hf_cache"
export HF_HUB_OFFLINE=1

RUN=runs/${SLURM_JOB_NAME}_$SLURM_ARRAY_JOB_ID/fold$FOLD
python -u model_training/train_steering_transformer/train.py \
    --n-folds $N_FOLDS --fold "$FOLD" --out-dir "$RUN/save" "$@"

echo "Finished $(date)"

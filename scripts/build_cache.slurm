#!/bin/bash
# Slurm job: decode all frames once and save data/driving_dataset/cache_66x200.npy.
# Needs no GPU, so it runs on a CPU node while the GPU queue is busy.
# Submit from the project root:   sbatch scripts/build_cache.slurm
#SBATCH --job-name=fsd-cache
#SBATCH --partition=cpu_med               # CPU nodes, max 4 h
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G                         # the finished array is ~1.8 GB
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
source /gpfs/softs/languages/anaconda3/2024.06/etc/profile.d/conda.sh
conda activate "$WORKDIR/envs/fsd"
cd "$SLURM_SUBMIT_DIR"
python -u model_training/train_steering_angle/driving_data.py
ls -lh data/driving_dataset/cache_66x200.npy
echo "Finished $(date)"

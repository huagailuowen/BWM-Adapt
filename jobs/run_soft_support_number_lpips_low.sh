#!/usr/bin/env bash
#SBATCH --job-name=soft-k12-lpips
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=1-2%2
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/soft-k12-lpips-%A_%a.out
#SBATCH --error=logs/soft-k12-lpips-%A_%a.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/scripts/evaluation" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec .venv/bin/python scripts/evaluation/score_soft_support_number_lpips.py --k "$SLURM_ARRAY_TASK_ID"

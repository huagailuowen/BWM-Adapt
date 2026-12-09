#!/usr/bin/env bash
#SBATCH --job-name=real-gm-repeat
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=80G|141G|180G
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --array=0-5%2
#SBATCH --requeue
#SBATCH --output=logs/methods/real-gm-repeat-%A_%a.out
#SBATCH --error=logs/methods/real-gm-repeat-%A_%a.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/evaluation/run_real_globalmean_repeat_regressions.py --index "$SLURM_ARRAY_TASK_ID"

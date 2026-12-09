#!/usr/bin/env bash
#SBATCH --job-name=real-k8-selected
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=80G|141G|180G
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --array=0-1%2
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/methods/real-k8-selected-%A_%a.out
#SBATCH --error=logs/methods/real-k8-selected-%A_%a.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/scripts/evaluation" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$SLURM_ARRAY_TASK_ID" in
  0) task=door ;;
  1) task=stick ;;
  *) exit 2 ;;
esac
exec .venv/bin/python scripts/evaluation/run_real_k8_selected.py --task "$task"

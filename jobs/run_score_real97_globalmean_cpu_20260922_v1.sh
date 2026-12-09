#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/real97-globalmean-score-%A_%a.out
#SBATCH --error=logs/real97-globalmean-score-%A_%a.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
: "${SLURM_JOB_ID:?Compute allocation required}"
MODE=${1:?door, ball, soft, or soft-aggregate}
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD:$PWD/scripts:$PWD/scripts/evaluation" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
CPU=.venv-real97-eval-20260909/bin/python
case "$MODE" in
  door|ball)
    exec "$CPU" "scripts/evaluation/score_real97_${MODE}_simlr6500.py" \
      --config "configs/evaluation/real97_${MODE}_simlr_globalmean_scores_20260922_v1.json" \
      --mode cpu --workers 12
    ;;
  soft)
    exec "$CPU" scripts/evaluation/score_real97_soft_simlr.py \
      --config configs/evaluation/real97_soft_simlr_globalmean_scores_20260922_v1.json \
      --shard "${SLURM_ARRAY_TASK_ID:?Soft scoring requires array 0-5}"
    ;;
  soft-aggregate)
    exec "$CPU" scripts/evaluation/score_real97_soft_simlr.py \
      --config configs/evaluation/real97_soft_simlr_globalmean_scores_20260922_v1.json \
      --aggregate-only
    ;;
  *) exit 2 ;;
esac

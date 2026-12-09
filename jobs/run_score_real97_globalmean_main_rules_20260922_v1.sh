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
#SBATCH --output=logs/real97-globalmean-main-%A_%a.out
#SBATCH --error=logs/real97-globalmean-main-%A_%a.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
: "${SLURM_JOB_ID:?Compute allocation required}"
MODE=${1:?door-ball, soft-track, soft-images, or soft-aggregate}
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/scripts/evaluation" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
case "$MODE" in
  door-ball)
    export CUDA_VISIBLE_DEVICES=""
    exec .venv/bin/python scripts/evaluation/score_real97_globalmean_main_rules.py
    ;;
  soft-track)
    export CUDA_VISIBLE_DEVICES=""
    exec .venv-real97-eval-20260909/bin/python \
      scripts/evaluation/score_real97_soft_globalmean_main_rules.py track \
      --shard "${SLURM_ARRAY_TASK_ID:?Soft tracking requires array 0-5}"
    ;;
  soft-images)
    .venv/bin/python scripts/check_real97_cuda.py --expected 1
    exec .venv/bin/python scripts/evaluation/score_real97_soft_globalmean_main_rules.py images
    ;;
  soft-aggregate)
    export CUDA_VISIBLE_DEVICES=""
    exec .venv-real97-eval-20260909/bin/python \
      scripts/evaluation/score_real97_soft_globalmean_main_rules.py aggregate
    ;;
  *) exit 2 ;;
esac

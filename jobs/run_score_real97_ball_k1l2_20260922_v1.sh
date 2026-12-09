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
#SBATCH --output=logs/real97-ball-k1l2-score-%j.out
#SBATCH --error=logs/real97-ball-k1l2-score-%j.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
: "${SLURM_JOB_ID:?Compute allocation required}"
VARIANT=${1:?cluster or globalmean}
MODE=${2:?cpu, lpips, or compare}
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/scripts/evaluation" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
if [[ "$MODE" == compare ]]; then
  export CUDA_VISIBLE_DEVICES=""
  exec .venv/bin/python scripts/evaluation/score_real97_ball_k1l2_main_rules.py
fi
case "$VARIANT" in
  cluster|globalmean) ;;
  *) echo "Unknown variant: $VARIANT" >&2; exit 2 ;;
esac
case "$MODE" in
  cpu)
    export CUDA_VISIBLE_DEVICES=""
    exec .venv-real97-eval-20260909/bin/python scripts/evaluation/score_real97_ball_simlr6500.py \
      --config "configs/evaluation/real97_ball_${VARIANT}_k1l2_scores_20260922_v1.json" \
      --mode cpu --workers 12
    ;;
  lpips)
    .venv/bin/python scripts/check_real97_cuda.py --expected 1
    exec .venv/bin/python scripts/evaluation/score_real97_ball_simlr6500.py \
      --config "configs/evaluation/real97_ball_${VARIANT}_k1l2_scores_20260922_v1.json" \
      --mode lpips
    ;;
  *) echo "Unknown scoring mode: $MODE" >&2; exit 2 ;;
esac

#!/usr/bin/env bash
#SBATCH --job-name=soft-globalmean60-score
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/soft-globalmean60-score-%A_%a.out
#SBATCH --error=logs/soft-globalmean60-score-%A_%a.err

set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
: "${SLURM_JOB_ID:?compute allocation required}"
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/scripts/evaluation${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

case "${1:?mode required}" in
  basic-track)
    export CUDA_VISIBLE_DEVICES=""
    exec .venv-real97-eval-20260909/bin/python scripts/evaluation/score_real97_soft_simlr.py \
      --config configs/evaluation/real97_soft_simlr_globalmean_60step_scores_20260924_v1.json \
      --shard "${SLURM_ARRAY_TASK_ID:?array index required}" ;;
  basic-aggregate)
    export CUDA_VISIBLE_DEVICES=""
    exec .venv-real97-eval-20260909/bin/python scripts/evaluation/score_real97_soft_simlr.py \
      --config configs/evaluation/real97_soft_simlr_globalmean_60step_scores_20260924_v1.json \
      --aggregate-only ;;
  formal-track)
    export CUDA_VISIBLE_DEVICES=""
    exec .venv-real97-eval-20260909/bin/python scripts/evaluation/score_real97_soft_globalmean_60step_main_rules.py \
      track --shard "${SLURM_ARRAY_TASK_ID:?array index required}" ;;
  formal-images)
    .venv/bin/python scripts/check_real97_cuda.py --expected 1
    exec .venv/bin/python scripts/evaluation/score_real97_soft_globalmean_60step_main_rules.py images ;;
  formal-aggregate)
    export CUDA_VISIBLE_DEVICES=""
    exec .venv-real97-eval-20260909/bin/python scripts/evaluation/score_real97_soft_globalmean_60step_main_rules.py aggregate ;;
  *) exit 2 ;;
esac

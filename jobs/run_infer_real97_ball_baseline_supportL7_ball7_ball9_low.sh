#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=80G|141G|180G
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/real97-ball-supportL7-%x-%j.out
#SBATCH --error=logs/real97-ball-supportL7-%x-%j.err

set -euo pipefail

ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"
: "${SLURM_JOB_ID:?Compute allocation required}"

METHOD="${1:?dino, ttt, or lora required}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

.venv/bin/python scripts/check_real97_cuda.py --expected 1

case "$METHOD" in
  dino)
    exec .venv/bin/python -u scripts/evaluation/infer_real97_ball_door_baselines.py \
      --task ball \
      --method dino \
      --config configs/evaluation/real97_ball_dino_supportL7_ball7_ball9_20260920_v1.json \
      --output outputs/infer_real97_ball_dino_step5500_supportL7_ball7_ball9_20260920_v1
    ;;
  ttt)
    exec .venv/bin/python -u scripts/evaluation/infer_real97_ttt_reference.py \
      --task ball \
      --config configs/evaluation/real97_ball_ttt_supportL7_ball7_ball9_20260920_v1.json \
      --output outputs/infer_real97_ball_ttt_step4144_supportL7_ball7_ball9_20260920_v1
    ;;
  lora)
    exec .venv/bin/python -u scripts/evaluation/infer_real97_lora_reference.py \
      --task ball \
      --config configs/evaluation/real97_ball_lora_supportL7_ball7_ball9_20260920_v1.json \
      --output outputs/infer_real97_ball_lora_tta_standard5500_supportL7_ball7_ball9_20260920_v1
    ;;
  *)
    echo "Unsupported method: $METHOD" >&2
    exit 2
    ;;
esac

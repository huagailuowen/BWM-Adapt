#!/usr/bin/env bash
#SBATCH --job-name=ball6500-Z-swap
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=80G|141G|180G
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/ball6500-Z-swap-%j.out
#SBATCH --error=logs/ball6500-Z-swap-%j.err

set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
: "${SLURM_JOB_ID:?compute allocation required}"
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/scripts/evaluation${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python scripts/check_real97_cuda.py --expected 1
exec .venv/bin/python scripts/evaluation/infer_real97_ball_cross_environment_z.py \
  --config configs/evaluation/real97_ball_dual6500_simlr_cross_z_level5_20261106_v1.json \
  --output outputs/infer_real97_ball_dual6500_simlr_fixedinput_crossZ_L05_20261106_v1

#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwm-inf-s1-88050
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

OUT_DIR=outputs/infer_stage1_88050_4chunk_3cases_${SLURM_JOB_ID}
mkdir -p "$OUT_DIR"

.venv/bin/python scripts/infer.py \
  --config configs/train/train_push_box_6fric_hidden_straight_4chunk_oracle_c1_stage1.yaml \
  --ckpt_path outputs/push_box_6fric_hidden_straight_4chunk_oracle_c1_stage1_40k_ga8_2gpu_88050/step-40200.safetensors \
  --output_path "$OUT_DIR" \
  --sample_indices 0,400,1000 \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260703

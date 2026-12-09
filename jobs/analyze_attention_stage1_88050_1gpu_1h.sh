#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwm-attn-88050
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=01:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

.venv/bin/python scripts/analyze_cross_attention.py \
  --config configs/train/train_push_box_6fric_hidden_straight_4chunk_oracle_c1_stage1.yaml \
  --checkpoint outputs/push_box_6fric_hidden_straight_4chunk_oracle_c1_stage1_40k_ga8_2gpu_88050/step-40200.safetensors \
  --indices 0,50,100,150,200,250 \
  --num_repeats 1 \
  --query_chunk_size 1024 \
  --include_query_maps \
  --output_json outputs/attention_stage1_88050_4chunk_oracle_c1.json \
  --output_csv outputs/attention_stage1_88050_4chunk_oracle_c1_layers.csv

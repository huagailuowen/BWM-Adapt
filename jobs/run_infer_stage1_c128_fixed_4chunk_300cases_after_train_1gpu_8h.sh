#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwm-inf-c128-300
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --dependency=afterok:88100
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

TRAIN_JOB=88100
SOURCE_CKPT=outputs/push_box_6fric_hidden_straight_4chunk_c128_fixed_stage1_40k_ga8_2gpu_${TRAIN_JOB}/step-40200.safetensors
if [ ! -f "$SOURCE_CKPT" ]; then
  echo "Missing dependency checkpoint: $SOURCE_CKPT" >&2
  exit 2
fi

INDICES=$(cat tmp/infer_stage1_88050_4chunk_300_indices.txt)
OUT_DIR=outputs/infer_stage1_c128_fixed_4chunk_300cases_${SLURM_JOB_ID}
RAW_DIR="$OUT_DIR/raw"
CMP_DIR="$OUT_DIR/comparisons"
mkdir -p "$RAW_DIR" "$CMP_DIR"

.venv/bin/python scripts/infer.py \
  --config configs/train/train_push_box_6fric_hidden_straight_4chunk_c128_fixed_stage1_40k_ga8.yaml \
  --ckpt_path "$SOURCE_CKPT" \
  --output_path "$RAW_DIR" \
  --sample_indices "$INDICES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260703

.venv/bin/python scripts/make_gt_pred_comparison.py \
  --metadata-path data/push_box_bwm_6fric_50pairs_straight_jitter_35_35_hidden_straight/train.jsonl \
  --dataset-base-path /afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_6fric_50pairs_straight_jitter_35_35_direct_lerobot_hai-machine_2026-06-29 \
  --pred-dir "$RAW_DIR" \
  --output-dir "$CMP_DIR" \
  --indices "$INDICES" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

find "$RAW_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/raw_videos.txt"
find "$CMP_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
echo "[summary] predictions=$(wc -l < "$OUT_DIR/raw_videos.txt") comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") output=$OUT_DIR source_ckpt=$SOURCE_CKPT"

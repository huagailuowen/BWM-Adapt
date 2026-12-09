#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwm-c128cmp3
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

INDICES=0,400,1000
OUT_DIR=outputs/compare_stage1_stage2_c128_3cases_${SLURM_JOB_ID}
C128_RAW="$OUT_DIR/c128_raw"
CMP_DIR="$OUT_DIR/comparisons"
mkdir -p "$C128_RAW" "$CMP_DIR"

.venv/bin/python scripts/infer.py \
  --config configs/train/train_push_box_6fric_hidden_straight_4chunk_c128_fixed_stage1_40k_ga8.yaml \
  --ckpt_path outputs/push_box_6fric_hidden_straight_4chunk_c128_fixed_stage1_40k_ga8_2gpu_88100/step-30000.safetensors \
  --output_path "$C128_RAW" \
  --sample_indices "$INDICES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260703

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path data/push_box_bwm_6fric_50pairs_straight_jitter_35_35_hidden_straight/train.jsonl \
  --dataset-base-path /afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_6fric_50pairs_straight_jitter_35_35_direct_lerobot_hai-machine_2026-06-29 \
  --pred "oracleC_stage1=outputs/infer_stage1_88050_4chunk_300cases_88093/raw" \
  --pred "x5_stage2_TTT=outputs/infer_stage2_88105_step327_3cases_88158/query_raw" \
  --pred "fixedC128_stage1=$C128_RAW" \
  --output-dir "$CMP_DIR" \
  --indices "$INDICES" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

find "$C128_RAW" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/c128_raw_videos.txt"
find "$CMP_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
echo "[summary] c128_raw=$(wc -l < "$OUT_DIR/c128_raw_videos.txt") comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") output=$OUT_DIR"

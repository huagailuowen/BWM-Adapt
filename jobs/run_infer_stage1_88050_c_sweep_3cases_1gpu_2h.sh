#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwm-s1-csweep3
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
OUT_DIR=outputs/infer_stage1_88050_4chunk_c_sweep_3cases_${SLURM_JOB_ID}
RAW_DIR="$OUT_DIR/raw"
CMP_DIR="$OUT_DIR/comparisons"
mkdir -p "$RAW_DIR" "$CMP_DIR"

for C in 0.00 0.25 0.50 0.75 1.00; do
  SAFE_C=${C/./p}
  C_DIR="$RAW_DIR/c_${SAFE_C}"
  mkdir -p "$C_DIR"
  .venv/bin/python scripts/infer.py \
    --config configs/train/train_push_box_6fric_hidden_straight_4chunk_oracle_c1_stage1.yaml \
    --ckpt_path outputs/push_box_6fric_hidden_straight_4chunk_oracle_c1_stage1_40k_ga8_2gpu_88050/step-40200.safetensors \
    --dataset_metadata_path data/push_box_bwm_6fric_50pairs_straight_jitter_35_35_hidden_straight/train.jsonl \
    --output_path "$C_DIR" \
    --sample_indices "$INDICES" \
    --physical_context_override "$C" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 20 \
    --quality 6 \
    --seed 20260703
done

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path data/push_box_bwm_6fric_50pairs_straight_jitter_35_35_hidden_straight/train.jsonl \
  --dataset-base-path /afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_6fric_50pairs_straight_jitter_35_35_direct_lerobot_hai-machine_2026-06-29 \
  --pred "C0.00=$RAW_DIR/c_0p00" \
  --pred "C0.25=$RAW_DIR/c_0p25" \
  --pred "C0.50=$RAW_DIR/c_0p50" \
  --pred "C0.75=$RAW_DIR/c_0p75" \
  --pred "C1.00=$RAW_DIR/c_1p00" \
  --output-dir "$CMP_DIR" \
  --indices "$INDICES" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

find "$RAW_DIR" -mindepth 2 -maxdepth 2 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/raw_videos.txt"
find "$CMP_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
echo "[summary] raw=$(wc -l < "$OUT_DIR/raw_videos.txt") comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") output=$OUT_DIR"

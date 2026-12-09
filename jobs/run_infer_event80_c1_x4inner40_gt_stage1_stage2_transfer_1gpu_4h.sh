#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-c1-x4i40
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

INDICES=5,105,205,285,385,425,515,595,695,795
TRANSFER_SOURCES=5,795
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine
CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c1_ordered_stage1_15300.yaml
BACKUP=outputs/checkpoint_backups/event80_group_latent_pre_timeout_20260709/c1_step6813
CKPT=${BACKUP}/step-6813.safetensors
TABLE=${BACKUP}/step-6813.context_table.json
STAGE1_DIR=outputs/infer_event80_curriculum_latest_gt_stage1_stage2_10active_89015/c1/stage1_raw

OUT_DIR=outputs/infer_event80_c1_x4inner40_gt_stage1_stage2_10active_${SLURM_JOB_ID}
STAGE2_DIR=${OUT_DIR}/stage2_ttt_raw
COMPARE_DIR=${OUT_DIR}/gt_stage1_stage2_comparisons
TRANSFER_DIR=${OUT_DIR}/stage2_latent_transfer_2x5
LOCAL_ROOT=/tmp/${USER}/bwm_event80_c1_x4i40_${SLURM_JOB_ID}
LOCAL_CKPT=${LOCAL_ROOT}/step-6813.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-6813.context_table.json
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
mkdir -p "$OUT_DIR" "$STAGE2_DIR" "$COMPARE_DIR" "$TRANSFER_DIR/raw" "$TRANSFER_DIR/grids" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

if [ ! -d "$STAGE1_DIR" ]; then
  echo "Missing reusable Stage1 predictions: ${STAGE1_DIR}" >&2
  exit 3
fi

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    echo "[stage] populate shared Wan model cache: ${LOCAL_MODEL}"
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  else
    echo "[stage] reuse shared Wan model cache: ${LOCAL_MODEL}"
  fi
) 9>"$MODEL_LOCK"

rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

echo "[start] job=${SLURM_JOB_ID} host=$(hostname) output=${OUT_DIR}"
echo "[config] C1 x4 inner schedule=0.24:10,0.12:10,0.04:10,0.012:10"

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$META" \
  --ttt_support_same_as_query \
  --ttt_adapt_scope context \
  --ttt_initial_context_table_path "$LOCAL_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/context_table_with_x4inner40_trajectory.svg" \
  --sample_indices "$INDICES" \
  --output_path "$STAGE2_DIR" \
  --comparison_output_path "$OUT_DIR/internal_comparisons_unused" \
  --stage2_inner_steps 40 \
  --stage2_inner_lr 0.24 \
  --stage2_inner_lr_schedule "0.24:10,0.12:10,0.04:10,0.012:10" \
  --stage2_inner_grad_clip 1.0 \
  --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 \
  --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260709

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Stage1_table_lookup=$STAGE1_DIR" \
  --pred "Stage2_x4_inner40=$STAGE2_DIR" \
  --output-dir "$COMPARE_DIR" \
  --indices "$INDICES" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --source_indices "$TRANSFER_SOURCES" \
  --targets_per_source 5 \
  --raw_output_path "$TRANSFER_DIR/raw" \
  --grid_output_path "$TRANSFER_DIR/grids" \
  --plan_output_path "$TRANSFER_DIR/transfer_plan.json" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260709

find "$COMPARE_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
find "$TRANSFER_DIR/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_grid_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") transfer_grids=$(wc -l < "$OUT_DIR/transfer_grid_videos.txt") output=${OUT_DIR}"

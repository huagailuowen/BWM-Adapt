#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-c1c32-s1s2
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=360G
#SBATCH --time=08:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

# Ten currently active friction groups, spread across the learned range, all at action_id=5.
INDICES=5,105,205,285,385,425,515,595,695,795
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine

BACKUP=outputs/checkpoint_backups/event80_group_latent_pre_timeout_20260709
C1_CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c1_ordered_stage1_15300.yaml
C32_CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_shared_stage1_15300.yaml
C1_CKPT=${BACKUP}/c1_step6813/step-6813.safetensors
C1_TABLE=${BACKUP}/c1_step6813/step-6813.context_table.json
C32_CKPT=${BACKUP}/c32_shared_step6814/step-6814.safetensors
C32_TABLE=${BACKUP}/c32_shared_step6814/step-6814.context_table.json

OUT_DIR=outputs/infer_event80_curriculum_latest_gt_stage1_stage2_10active_${SLURM_JOB_ID}
LOCAL_ROOT=/tmp/${USER}/bwm_event80_curriculum_infer_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
LOCAL_CKPT_DIR=${LOCAL_ROOT}/checkpoints
mkdir -p "$OUT_DIR" "$LOCAL_CKPT_DIR" "$SHARED_ROOT" logs/slurm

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

echo "[stage] copy protected checkpoints and tables to node-local storage"
rsync -a "$C1_CKPT" "$LOCAL_CKPT_DIR/c1_step6813.safetensors"
rsync -a "$C1_TABLE" "$LOCAL_CKPT_DIR/c1_step6813.context_table.json"
rsync -a "$C32_CKPT" "$LOCAL_CKPT_DIR/c32_step6814.safetensors"
rsync -a "$C32_TABLE" "$LOCAL_CKPT_DIR/c32_step6814.context_table.json"

run_variant() {
  local name=$1
  local config=$2
  local ckpt=$3
  local table=$4
  local inner_steps=$5
  local inner_lr=$6
  local inner_schedule=$7
  local variant_dir=${OUT_DIR}/${name}
  local stage1_dir=${variant_dir}/stage1_raw
  local stage2_dir=${variant_dir}/stage2_ttt_raw
  local compare_dir=${variant_dir}/gt_stage1_stage2_comparisons

  mkdir -p "$stage1_dir" "$stage2_dir" "$compare_dir"
  echo "[${name}] stage1 table-lookup inference"
  .venv/bin/python scripts/infer.py \
    --config "$config" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$ckpt" \
    --physical_context_table_path "$table" \
    --output_path "$stage1_dir" \
    --sample_indices "$INDICES" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 20 \
    --quality 6 \
    --seed 20260709

  echo "[${name}] stage2 mean-init context TTT inference"
  .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$config" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$ckpt" \
    --stage2_ckpt_path "$ckpt" \
    --support_metadata_path "$META" \
    --ttt_support_same_as_query \
    --ttt_adapt_scope context \
    --ttt_initial_context_table_path "$table" \
    --ttt_context_table_path "$table" \
    --ttt_context_trajectory_path "$variant_dir/context_trajectory.jsonl" \
    --ttt_context_pca_output_path "$variant_dir/context_table_with_ttt_trajectory.svg" \
    --sample_indices "$INDICES" \
    --output_path "$stage2_dir" \
    --comparison_output_path "$variant_dir/internal_comparisons_unused" \
    --stage2_inner_steps "$inner_steps" \
    --stage2_inner_lr "$inner_lr" \
    --stage2_inner_lr_schedule "$inner_schedule" \
    --stage2_inner_grad_clip 1.0 \
    --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min 0.0 \
    --stage2_context_clamp_max 1.0 \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 20 \
    --quality 6 \
    --seed 20260709

  echo "[${name}] render GT | Stage1 | Stage2 comparisons"
  .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --pred "Stage1_table_lookup=$stage1_dir" \
    --pred "Stage2_TTT=$stage2_dir" \
    --output-dir "$compare_dir" \
    --indices "$INDICES" \
    --width 224 \
    --height 224 \
    --fps 20 \
    --quality 6

  find "$compare_dir" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$variant_dir/comparison_videos.txt"
  echo "[${name}] complete comparisons=$(wc -l < "$variant_dir/comparison_videos.txt")"
}

echo "[start] job=${SLURM_JOB_ID} host=$(hostname) indices=${INDICES} output=${OUT_DIR}"
CUDA_VISIBLE_DEVICES=0 run_variant \
  c1 \
  "$C1_CONFIG" \
  "$LOCAL_CKPT_DIR/c1_step6813.safetensors" \
  "$LOCAL_CKPT_DIR/c1_step6813.context_table.json" \
  20 \
  0.18 \
  "0.18:5,0.09:5,0.03:5,0.009:5" \
  > "$OUT_DIR/c1_inference.log" 2>&1 &
c1_pid=$!

CUDA_VISIBLE_DEVICES=1 run_variant \
  c32_shared \
  "$C32_CONFIG" \
  "$LOCAL_CKPT_DIR/c32_step6814.safetensors" \
  "$LOCAL_CKPT_DIR/c32_step6814.context_table.json" \
  40 \
  0.60 \
  "0.60:10,0.30:10,0.10:10,0.03:10" \
  > "$OUT_DIR/c32_inference.log" 2>&1 &
c32_pid=$!

status=0
wait "$c1_pid" || status=1
wait "$c32_pid" || status=1

find "$OUT_DIR" -path '*/gt_stage1_stage2_comparisons/*.mp4' -printf '%p\n' | sort > "$OUT_DIR/all_comparison_videos.txt"
echo "[summary] status=${status} comparisons=$(wc -l < "$OUT_DIR/all_comparison_videos.txt") output=${OUT_DIR}"
exit "$status"

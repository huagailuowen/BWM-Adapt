#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-c1c32-xfer
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=360G
#SBATCH --time=04:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 SOURCE_INFERENCE_JOB_ID" >&2
  exit 2
fi

SOURCE_JOB_ID=$1
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

# action_id=5 sources at the two ends of the trained friction range.
SOURCE_INDICES=5,795
SOURCE_ROOT=outputs/infer_event80_curriculum_latest_gt_stage1_stage2_10active_${SOURCE_JOB_ID}
BACKUP=outputs/checkpoint_backups/event80_group_latent_pre_timeout_20260709
C1_CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c1_ordered_stage1_15300.yaml
C32_CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_shared_stage1_15300.yaml
C1_CKPT=${BACKUP}/c1_step6813/step-6813.safetensors
C32_CKPT=${BACKUP}/c32_shared_step6814/step-6814.safetensors
C1_TRAJ=${SOURCE_ROOT}/c1/context_trajectory.jsonl
C32_TRAJ=${SOURCE_ROOT}/c32_shared/context_trajectory.jsonl

OUT_DIR=outputs/infer_event80_curriculum_stage2_latent_transfer_2x5_from${SOURCE_JOB_ID}_${SLURM_JOB_ID}
LOCAL_ROOT=/tmp/${USER}/bwm_event80_transfer_${SLURM_JOB_ID}
LOCAL_CKPT_DIR=${LOCAL_ROOT}/checkpoints
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
mkdir -p "$OUT_DIR" "$LOCAL_CKPT_DIR" "$SHARED_ROOT" logs/slurm

if [ ! -f "$C1_TRAJ" ] || [ ! -f "$C32_TRAJ" ]; then
  echo "Missing source trajectories under ${SOURCE_ROOT}" >&2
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

rsync -a "$C1_CKPT" "$LOCAL_CKPT_DIR/c1_step6813.safetensors"
rsync -a "$C32_CKPT" "$LOCAL_CKPT_DIR/c32_step6814.safetensors"

run_transfer() {
  local name=$1
  local config=$2
  local ckpt=$3
  local trajectory=$4
  local variant_dir=${OUT_DIR}/${name}
  mkdir -p "$variant_dir/raw" "$variant_dir/grids"

  .venv/bin/python scripts/infer_context_transfer_grid.py \
    --config "$config" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$ckpt" \
    --trajectory_path "$trajectory" \
    --source_indices "$SOURCE_INDICES" \
    --targets_per_source 5 \
    --raw_output_path "$variant_dir/raw" \
    --grid_output_path "$variant_dir/grids" \
    --plan_output_path "$variant_dir/transfer_plan.json" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 20 \
    --quality 6 \
    --seed 20260709

  find "$variant_dir/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$variant_dir/grid_videos.txt"
  echo "[${name}] grids=$(wc -l < "$variant_dir/grid_videos.txt")"
}

echo "[start] source_job=${SOURCE_JOB_ID} source_indices=${SOURCE_INDICES} output=${OUT_DIR}"
CUDA_VISIBLE_DEVICES=0 run_transfer \
  c1 \
  "$C1_CONFIG" \
  "$LOCAL_CKPT_DIR/c1_step6813.safetensors" \
  "$C1_TRAJ" \
  > "$OUT_DIR/c1_transfer.log" 2>&1 &
c1_pid=$!

CUDA_VISIBLE_DEVICES=1 run_transfer \
  c32_shared \
  "$C32_CONFIG" \
  "$LOCAL_CKPT_DIR/c32_step6814.safetensors" \
  "$C32_TRAJ" \
  > "$OUT_DIR/c32_transfer.log" 2>&1 &
c32_pid=$!

status=0
wait "$c1_pid" || status=1
wait "$c32_pid" || status=1
find "$OUT_DIR" -path '*/grids/*.mp4' -printf '%p\n' | sort > "$OUT_DIR/all_grid_videos.txt"
echo "[summary] status=${status} grids=$(wc -l < "$OUT_DIR/all_grid_videos.txt") output=${OUT_DIR}"
exit "$status"

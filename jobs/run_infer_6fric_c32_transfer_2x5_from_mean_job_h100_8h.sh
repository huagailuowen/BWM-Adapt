#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=inf6f-c32-xfer40
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 MEAN_INNER_JOB_ID" >&2
  exit 2
fi

MEAN_JOB_ID="$1"
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

SOURCE_INDICES=0,25,50,75,100,125,150,175,200,250
C32_CONFIG=configs/train/train_push_box_6fric_65_105_grouped_c32_sharedinit_alternating4f4a_stage1_6k.yaml
C32_CKPT=outputs/push_box_6fric_65_105_grouped_c32_sharedinit_alternating4f4a_stage1_6k_2gpu_88730/step-5000.safetensors
TRAJ=outputs/infer_6fric_c32_meaninner40_ttt_10cases_${MEAN_JOB_ID}/context_trajectory.jsonl

OUT_DIR=outputs/infer_6fric_c32_transfer_2x5_from${MEAN_JOB_ID}_${SLURM_JOB_ID}
RAW_DIR="$OUT_DIR/raw"
GRID_DIR="$OUT_DIR/grids"
mkdir -p "$RAW_DIR" "$GRID_DIR" logs/slurm

if [ ! -f "$TRAJ" ]; then
  echo "Missing trajectory from mean-inner job: $TRAJ" >&2
  exit 3
fi

SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT_DIR=${SHARED_TMP_ROOT}/c32_grouped_step5000
LOCAL_CKPT=${LOCAL_CKPT_DIR}/step-5000.safetensors
MODEL_LOCK=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock
CKPT_LOCK=${SHARED_TMP_ROOT}/c32_grouped_step5000.lock
mkdir -p "$SHARED_TMP_ROOT" "$LOCAL_CKPT_DIR"

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    echo "[stage] populate shared model cache ${LOCAL_MODEL}"
    rm -rf "$LOCAL_MODEL"
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  else
    echo "[stage] reuse shared model cache ${LOCAL_MODEL}"
  fi
) 9>"$MODEL_LOCK"

(
  flock 8
  if [ ! -f "${LOCAL_CKPT}.copy_complete" ]; then
    echo "[stage] populate shared C32 ckpt cache ${LOCAL_CKPT_DIR}"
    rm -rf "$LOCAL_CKPT_DIR"
    mkdir -p "$LOCAL_CKPT_DIR"
    rsync -a "$C32_CKPT" "$LOCAL_CKPT"
    touch "${LOCAL_CKPT}.copy_complete"
  else
    echo "[stage] reuse shared C32 ckpt cache ${LOCAL_CKPT_DIR}"
  fi
) 8>"$CKPT_LOCK"

echo "[start] job=${SLURM_JOB_ID} host=$(hostname) mean_job=${MEAN_JOB_ID} output=${OUT_DIR}"
echo "[config] source_indices=${SOURCE_INDICES} targets_per_source=5 trajectory=${TRAJ}"
du -sh "$SHARED_TMP_ROOT" || true

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$C32_CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$TRAJ" \
  --source_indices "$SOURCE_INDICES" \
  --targets_per_source 5 \
  --raw_output_path "$RAW_DIR" \
  --grid_output_path "$GRID_DIR" \
  --plan_output_path "$OUT_DIR/transfer_plan.json" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260708

find "$OUT_DIR" -maxdepth 4 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/videos.txt"
echo "[summary] videos=$(wc -l < "$OUT_DIR/videos.txt") output=$OUT_DIR"

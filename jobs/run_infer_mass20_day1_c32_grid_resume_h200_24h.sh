#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=mass-c32-grid
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

EVAL_JOB=90427
ROOT=outputs/infer_mass20_day1_c32_stage1_stage2_grid_${EVAL_JOB}
MANIFEST=${ROOT}/evaluation_manifest.txt
CONFIG=configs/train/train_mass20_collision_full61_curriculum_c32_old_random_stage1_4300.yaml
SOURCES=80,83,86,89,91,93,94,95,97,99
TRANSFER_ROOT=${ROOT}/same_mass_other_speeds
LOCAL_ROOT=/tmp/${USER}/mass20_day1_c32_grid_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
mkdir -p "$TRANSFER_ROOT/raw" "$TRANSFER_ROOT/grids" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

CKPT=$(awk -F= '$1 == "checkpoint" {print substr($0, index($0, "=") + 1)}' "$MANIFEST")
if [ -z "$CKPT" ] || [ ! -f "$CKPT" ]; then
  echo "Missing checkpoint from $MANIFEST: $CKPT" >&2
  exit 3
fi
LOCAL_CKPT=${LOCAL_ROOT}/$(basename "$CKPT")
rsync -a "$CKPT" "$LOCAL_CKPT"

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    echo "[stage] populate shared model cache ${LOCAL_MODEL}"
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  else
    echo "[stage] reuse shared model cache ${LOCAL_MODEL}"
  fi
) 9>"$MODEL_LOCK"

echo "[start] resume grid checkpoint=$CKPT sources=$SOURCES root=$ROOT"

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$ROOT/context_trajectory.jsonl" \
  --source_indices "$SOURCES" \
  --targets_per_source 8 \
  --parameter_label mass_kg \
  --raw_output_path "$TRANSFER_ROOT/raw" \
  --grid_output_path "$TRANSFER_ROOT/grids" \
  --plan_output_path "$TRANSFER_ROOT/transfer_plan.json" \
  --skip_existing \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260717

for path in "$TRANSFER_ROOT"/grids/*_2x5_gt_transfer.mp4; do
  [ -e "$path" ] || continue
  base=$(basename "$path")
  renamed=${base/_2x5_/_2x8_}
  mv "$path" "$TRANSFER_ROOT/grids/ID_${renamed/_mu/_masskg}"
done

find "$TRANSFER_ROOT/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$ROOT/transfer_grid_videos.txt"
find "$TRANSFER_ROOT/raw" -name '*.mp4' -printf '%p\n' | sort > "$ROOT/transfer_raw_videos.txt"
echo "[summary] grids=$(wc -l < "$ROOT/transfer_grid_videos.txt") transfers=$(wc -l < "$ROOT/transfer_raw_videos.txt") root=$ROOT"

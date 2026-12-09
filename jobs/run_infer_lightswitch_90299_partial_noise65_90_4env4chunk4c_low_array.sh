#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls90299-n6590
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:1
#SBATCH --array=0-3%4
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%A_%a.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%A_%a.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

CONFIG=configs/train/train_lightswitch_fixedclose_nopause_environment4_c32_model1000_alternating200_independent_windows_stage1_16300.yaml
CKPT=outputs/frozen_eval_checkpoints/90299/step-3696.safetensors
TABLE=outputs/frozen_eval_checkpoints/90299/step-3696.context_table.json

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    SOURCE_GROUP=0
    SAMPLE_INDICES=0,1,369,374
    ;;
  1)
    SOURCE_GROUP=1
    SAMPLE_INDICES=7,8,281,277
    ;;
  2)
    SOURCE_GROUP=2
    SAMPLE_INDICES=33,32,115,120
    ;;
  3)
    SOURCE_GROUP=3
    SAMPLE_INDICES=36,37,284,288
    ;;
  *)
    echo "Unexpected array task ${SLURM_ARRAY_TASK_ID}" >&2
    exit 2
    ;;
esac

OUT=outputs/infer_lightswitch_90299_partial_noise65_90_4env4chunk4c_${SLURM_ARRAY_JOB_ID}
LOCAL=/tmp/$USER/lightswitch_90299_partial_noise_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
SHARED=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL/model.safetensors
LOCAL_TABLE=$LOCAL/context_table.json

mkdir -p "$OUT" "$LOCAL" "$SHARED" logs/slurm

(
  flock 9
  if [ ! -f "$LOCAL_MODEL/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$SHARED/Wan2.2-TI2V-5B.lock"

rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

nvidia-smi

.venv/bin/python scripts/infer_lightswitch_partial_noise_context_grid.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" \
  --frame_stride 3 \
  --source_group "$SOURCE_GROUP" \
  --sample_indices "$SAMPLE_INDICES" \
  --noise_sigmas 0.65,0.90 \
  --experiment_output_path "$OUT" \
  --skip_existing \
  --num_inference_steps 25 \
  --sigma_shift 5 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260729

(
  flock 8
  COMPLETE_COUNT=$(find "$OUT" -maxdepth 1 -type f -name 'complete_env*.json' | wc -l)
  if [ "$COMPLETE_COUNT" -eq 4 ]; then
    find "$OUT/grids" -type f -name '*.mp4' -printf '%p\n' | sort > "$OUT/grid_videos.txt"
    find "$OUT/raw" -type f -name '*.mp4' -printf '%p\n' | sort > "$OUT/raw_videos.txt"
    GRID_COUNT=$(wc -l < "$OUT/grid_videos.txt")
    RAW_COUNT=$(wc -l < "$OUT/raw_videos.txt")
    cat > "$OUT/experiment_complete.json" <<EOF
{
  "complete": true,
  "grid_videos": $GRID_COUNT,
  "raw_predictions": $RAW_COUNT,
  "expected_grid_videos": 32,
  "expected_raw_predictions": 128
}
EOF
    echo "[summary] raw=$RAW_COUNT grids=$GRID_COUNT output=$OUT"
  fi
) 8>"$OUT/.aggregate.lock"

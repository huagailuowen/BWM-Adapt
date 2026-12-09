#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ball2300-grad
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=250G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

TRAIN_JOB=101064
TRAIN_ROOT=outputs/real_ball_friction_align_medium_7env_60f_1view_c32_random_oldmethod_4gpu_3env6skill_stage1_5500_${TRAIN_JOB}
PROTECTED_ROOT=${TRAIN_ROOT}/protected_checkpoints/step-2300
SOURCE_CKPT=${PROTECTED_ROOT}/step-2300.safetensors
SOURCE_TABLE=${PROTECTED_ROOT}/step-2300.context_table.json
CONFIG=configs/train/train_real_ball_friction_align_medium_7env_60f_curriculum_c32_random_oldmethod_4gpu_3env6skill_stage1_5500.yaml
SOURCE_DATA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/ball_friction_8_17_align_medium
SOURCE_META=data/real_ball_friction_align_medium_7env_60f_1prefix9impact_1view_20260818/train.jsonl
OUT_DIR=outputs/analyze_real_ball_friction_align_medium_step2300_flow_gradient_${SLURM_JOB_ID}

SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
LOCAL_DATA=${SHARED_ROOT}/datasets_real/ball_friction_align_medium_7env_1view_20260818
LOCAL_CKPT=${SHARED_ROOT}/checkpoints/ball_friction_align_medium_101064_step2300.safetensors
LOCAL_TABLE=${SHARED_ROOT}/checkpoints/ball_friction_align_medium_101064_step2300.context_table.json

for required in "$SOURCE_CKPT" "$SOURCE_TABLE" "$CONFIG" "$SOURCE_META"; do
  [[ -s "$required" ]] || { echo "Missing required input: $required" >&2; exit 3; }
done

mkdir -p "$OUT_DIR" "$SHARED_ROOT/checkpoints" logs/slurm

(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" ]]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$SHARED_ROOT/Wan2.2-TI2V-5B.lock"

(
  flock 8
  if [[ ! -f "${LOCAL_CKPT}.copy_complete" || ! -s "$LOCAL_CKPT" ]]; then
    rsync -a "$SOURCE_CKPT" "$LOCAL_CKPT"
    touch "${LOCAL_CKPT}.copy_complete"
  fi
  rsync -a "$SOURCE_TABLE" "$LOCAL_TABLE"
) 8>"$SHARED_ROOT/ball_friction_align_medium_101064_step2300.lock"

(
  flock 7
  mkdir -p "$LOCAL_DATA"
  rsync -a --delete "$SOURCE_DATA/" "$LOCAL_DATA/"
) 7>"$SHARED_ROOT/real_ball_friction_align_medium_7env_1view_20260818.lock"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

echo "[analysis_start] job=${SLURM_JOB_ID} checkpoint=${SOURCE_CKPT} output=${OUT_DIR}"
echo "[audit] 7 balls x 2 balanced impact levels x timestep indices 100,500,900 = 42 forwards"
echo "[roi] source polygon=0,185;640,135;640,315;0,365 candidate weight=6x normalized"

.venv/bin/python scripts/analyze_flow_gradient_roi.py \
  --config "$CONFIG" \
  --dataset_base_path "$LOCAL_DATA" \
  --dataset_metadata_path "$SOURCE_META" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --context_table_path "$LOCAL_TABLE" \
  --output_path "$OUT_DIR" \
  --samples_per_environment 2 \
  --timestep_indices "100,500,900" \
  --analysis_seed 20260819 \
  --roi_source_width 640 \
  --roi_source_height 480 \
  --roi_source_polygon "0,185;640,135;640,315;0,365" \
  --roi_weight 6.0

echo "[analysis_done] output=${OUT_DIR}"

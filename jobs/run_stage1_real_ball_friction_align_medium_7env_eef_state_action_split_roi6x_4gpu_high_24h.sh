#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ball-eefsa-roi6x
#SBATCH -p yejin
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_real_ball_friction_align_medium_7env_60f_eef_state_action_episode90_10_c32_random_oldmethod_roi6x_4gpu_3env6skill_stage1_5500.yaml
METADATA_DIR=data/real_ball_friction_align_medium_7env_60f_eef_state_action_episode90_10_20260828
RUN_TAG=real_ball_friction_align_medium_7env_60f_eef_state_action_episode90_10_c32_random_oldmethod_roi6x_4gpu_3env6skill_stage1_5500
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml
OUT_DIR=./outputs/${RUN_TAG}_${SLURM_JOB_ID}
SOURCE_DATA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/ball_friction_8_17_align_medium
SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT_PATH=${SHARED_TMP_ROOT}/ckpt/BLM/step-12000.safetensors
LOCAL_DATA=${SHARED_TMP_ROOT}/datasets_real/ball_friction_align_medium_7env_1view_20260818
MODEL_LOCK=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock
CKPT_LOCK=${SHARED_TMP_ROOT}/ckpt.lock
DATA_LOCK=${SHARED_TMP_ROOT}/real_ball_friction_align_medium_7env_1view_20260818.lock

test -s "${METADATA_DIR}/train.jsonl"
test -s "${METADATA_DIR}/test.jsonl"
test -s "${METADATA_DIR}/episode_split.jsonl"
test -s "${METADATA_DIR}/eef_state_action_stats.json"

mkdir -p logs/slurm tmp/run_configs outputs "$OUT_DIR/input_manifest" "$SHARED_TMP_ROOT"
cp "$BASE_CONFIG" "$RUN_CONFIG"
cp "${METADATA_DIR}/manifest_summary.json" \
   "${METADATA_DIR}/episode_split.jsonl" \
   "${METADATA_DIR}/eef_state_action_stats.json" \
   "$OUT_DIR/input_manifest/"

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  fi
) 9>"$MODEL_LOCK"

(
  flock 8
  if [ ! -f "${LOCAL_CKPT_PATH}.copy_complete" ] || [ ! -f "$LOCAL_CKPT_PATH" ]; then
    mkdir -p "$(dirname "$LOCAL_CKPT_PATH")"
    rsync -a ckpt/BLM/ "$(dirname "$LOCAL_CKPT_PATH")/"
    touch "${LOCAL_CKPT_PATH}.copy_complete"
  fi
) 8>"$CKPT_LOCK"

(
  flock 7
  mkdir -p "$LOCAL_DATA"
  rsync -a --delete "$SOURCE_DATA/" "$LOCAL_DATA/"
) 7>"$DATA_LOCK"

sed -i \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  -e "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"${LOCAL_MODEL}\"|" \
  -e "s|ckpt/BLM/step-12000.safetensors|${LOCAL_CKPT_PATH}|" \
  -e "s|${SOURCE_DATA}|${LOCAL_DATA}|" \
  "$RUN_CONFIG"

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[start] job=${SLURM_JOB_ID} output=${OUT_DIR} gpus=4 priority=high condition=eef_state_action"
echo "[action] [eef_pose_t, eef_pose_t+1], 14D, next sampled parquet row, no joint condition"
echo "[split] episode-level randomized 90/10; exact manifest copied to ${OUT_DIR}/input_manifest"
echo "[batch] per_gpu=3env*6distinct_skill=18 global=72"
echo "[schedule] model1-300; initial4 cycle301-1300; add3 cycle1301-2300; then C200/model200"
echo "[spatial loss] fixed polygon=(100,218);(640,175);(640,302);(100,335), ROI weight=6x normalized"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16
export NCCL_DEBUG=WARN
export BWM_LOCAL_CHECKPOINT_ROOT=/tmp/${USER}/bwm_grouped_checkpoints/${SLURM_JOB_ID}

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 4 \
  --num_cpu_threads_per_process 16 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG" --find_unused_parameters

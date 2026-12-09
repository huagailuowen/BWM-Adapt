#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=realfric-c32
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=2-00:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_real_friction_slope_2env_joint_state_action_stride2_c32_random_4gpu_3slot6chunk_alt200_stage1_5500.yaml
RUN_TAG=real_friction_slope_2env_c32_random_4h200_3slot6chunk_alt200_stage1_5500
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml
OUT_DIR=./outputs/${RUN_TAG}_${SLURM_JOB_ID}
SOURCE_DATA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/friction_slope
SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT_PATH=${SHARED_TMP_ROOT}/ckpt/BLM/step-12000.safetensors
LOCAL_DATA=${SHARED_TMP_ROOT}/datasets_real/friction_slope
MODEL_LOCK=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock
CKPT_LOCK=${SHARED_TMP_ROOT}/ckpt.lock
DATA_LOCK=${SHARED_TMP_ROOT}/real_friction_slope.lock

mkdir -p logs/slurm tmp/run_configs outputs "$OUT_DIR" "$SHARED_TMP_ROOT"
cp "$BASE_CONFIG" "$RUN_CONFIG"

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
    rsync -a ckpt/ "${SHARED_TMP_ROOT}/ckpt/"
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

echo "[start] job=${SLURM_JOB_ID} output=${OUT_DIR} gpus=4 type=H200-low"
echo "[batch] per_gpu=3slots*6chunks=18 global=72 balanced_env_chunks=36+36"
echo "[schedule] model=1-300 then context/model alternating every 200 through step 5500"
echo "[data] local=${LOCAL_DATA} raw_window=80 stride=2 unique_frames=40 model_frames=41"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 4 \
  --num_cpu_threads_per_process 8 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG" --find_unused_parameters

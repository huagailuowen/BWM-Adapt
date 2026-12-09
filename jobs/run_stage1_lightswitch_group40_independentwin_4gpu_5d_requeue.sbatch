#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=lsg40indlo
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=5-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_lightswitch_group40_curriculum_c32_independent_windows_stage1_16300.yaml
RUN_TAG=lightswitch_group40_c32_independentwin_low4gpu_requeue
OUT_DIR=./outputs/${RUN_TAG}_${SLURM_JOB_ID}
RESTART_COUNT=${SLURM_RESTART_COUNT:-0}
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}_restart${RESTART_COUNT}.yaml
SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
LOCAL_BASE_CKPT=${SHARED_TMP_ROOT}/ckpt/BLM/step-12000.safetensors
LOCAL_RESTART_ROOT=/tmp/${USER}/${RUN_TAG}_${SLURM_JOB_ID}_restart${RESTART_COUNT}
MODEL_LOCK=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock
CKPT_LOCK=${SHARED_TMP_ROOT}/ckpt.lock

mkdir -p logs/slurm tmp/run_configs outputs "$OUT_DIR" "$SHARED_TMP_ROOT" "$LOCAL_RESTART_ROOT"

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
  if [ ! -f "${LOCAL_BASE_CKPT}.copy_complete" ] || [ ! -f "$LOCAL_BASE_CKPT" ]; then
    mkdir -p "$(dirname "$LOCAL_BASE_CKPT")"
    rsync -a ckpt/ "${SHARED_TMP_ROOT}/ckpt/"
    touch "${LOCAL_BASE_CKPT}.copy_complete"
  fi
) 8>"$CKPT_LOCK"

LATEST_CKPT=""
LATEST_CONTEXT=""
while IFS= read -r candidate; do
  context="${candidate%.safetensors}.context_table.json"
  if [ -f "$context" ]; then
    LATEST_CKPT="$candidate"
    LATEST_CONTEXT="$context"
    break
  fi
done < <(find "$OUT_DIR" -maxdepth 1 -type f -name 'step-*.safetensors' | sort -Vr)

RESUME_STEP=0
SOURCE_CKPT=$LOCAL_BASE_CKPT
SOURCE_CONTEXT=""
if [ -n "$LATEST_CKPT" ]; then
  RESUME_STEP=$(basename "$LATEST_CKPT" | sed -E 's/^step-([0-9]+)\.safetensors$/\1/')
  SOURCE_CKPT=${LOCAL_RESTART_ROOT}/step-${RESUME_STEP}.safetensors
  SOURCE_CONTEXT=${LOCAL_RESTART_ROOT}/step-${RESUME_STEP}.context_table.json
  rsync -a "$LATEST_CKPT" "$SOURCE_CKPT"
  rsync -a "$LATEST_CONTEXT" "$SOURCE_CONTEXT"
  echo "[resume] restart_count=${RESTART_COUNT} step=${RESUME_STEP} checkpoint=${LATEST_CKPT}"
else
  echo "[resume] restart_count=${RESTART_COUNT} no complete checkpoint; starting from BLM"
fi

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  -e "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"${LOCAL_MODEL}\"|" \
  -e "s|^  ckpt_path: .*|  ckpt_path: \"${SOURCE_CKPT}\"|" \
  -e "s|^  grouped_context_resume_step: .*|  grouped_context_resume_step: ${RESUME_STEP}|" \
  "$RUN_CONFIG"
if [ -n "$SOURCE_CONTEXT" ]; then
  sed -i \
    -e "s|^  grouped_context_resume_context_table: .*|  grouped_context_resume_context_table: \"${SOURCE_CONTEXT}\"|" \
    "$RUN_CONFIG"
fi

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[start] job=${SLURM_JOB_ID} restart=${RESTART_COUNT} resume_step=${RESUME_STEP} output=${OUT_DIR}"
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

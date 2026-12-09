#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=realfric-c32lo
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_real_friction_slope_2env_joint_state_action_stride2_c32_random_4gpu_3slot6chunk_alt200_stage1_5500.yaml
RUN_TAG=real_friction_slope_2env_c32_random_low_requeue_4h200_3slot6chunk_alt200_stage1_5500
OUT_DIR=./outputs/${RUN_TAG}_${SLURM_JOB_ID}
RESTART_COUNT=${SLURM_RESTART_COUNT:-0}
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}_restart${RESTART_COUNT}.yaml
SOURCE_DATA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/friction_slope
SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
LOCAL_BASE_CKPT=${SHARED_TMP_ROOT}/ckpt/BLM/step-12000.safetensors
LOCAL_DATA=${SHARED_TMP_ROOT}/datasets_real/friction_slope
LOCAL_RESTART_ROOT=/tmp/${USER}/${RUN_TAG}_${SLURM_JOB_ID}_restart${RESTART_COUNT}
MODEL_LOCK=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock
CKPT_LOCK=${SHARED_TMP_ROOT}/ckpt.lock
DATA_LOCK=${SHARED_TMP_ROOT}/real_friction_slope.lock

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

(
  flock 7
  mkdir -p "$LOCAL_DATA"
  rsync -a --delete "$SOURCE_DATA/" "$LOCAL_DATA/"
) 7>"$DATA_LOCK"

is_model_phase() {
  local step=$1
  if (( step <= 300 )); then
    return 0
  fi
  local block=$(( (step - 301) / 200 ))
  (( block % 2 == 1 ))
}

RESUME_STEP=0
SOURCE_CONTEXT=""
shopt -s nullglob
for context in "$OUT_DIR"/step-*.context_table.json; do
  name=$(basename "$context")
  if [[ ! "$name" =~ ^step-([0-9]+)\.context_table\.json$ ]]; then
    continue
  fi
  step=$((10#${BASH_REMATCH[1]}))
  marker="$OUT_DIR/.step-${step}.safetensors.complete"
  if [ ! -f "$marker" ]; then
    continue
  fi
  if is_model_phase "$step" && [ ! -f "$OUT_DIR/step-${step}.safetensors" ]; then
    continue
  fi
  if (( step > RESUME_STEP )); then
    RESUME_STEP=$step
    SOURCE_CONTEXT=$context
  fi
done

MODEL_STEP=0
SOURCE_MODEL=""
if (( RESUME_STEP > 0 )); then
  for model in "$OUT_DIR"/step-*.safetensors; do
    name=$(basename "$model")
    if [[ ! "$name" =~ ^step-([0-9]+)\.safetensors$ ]]; then
      continue
    fi
    step=$((10#${BASH_REMATCH[1]}))
    if (( step > RESUME_STEP || step <= MODEL_STEP )); then
      continue
    fi
    if [ ! -f "$OUT_DIR/step-${step}.context_table.json" ] \
      || [ ! -f "$OUT_DIR/.step-${step}.safetensors.complete" ]; then
      continue
    fi
    MODEL_STEP=$step
    SOURCE_MODEL=$model
  done
fi

SOURCE_CKPT=$LOCAL_BASE_CKPT
LOCAL_CONTEXT=""
if (( RESUME_STEP > 0 )); then
  if [ -z "$SOURCE_MODEL" ]; then
    echo "Refusing unsafe resume: context step ${RESUME_STEP} has no complete earlier model." >&2
    exit 4
  fi
  SOURCE_CKPT=${LOCAL_RESTART_ROOT}/step-${MODEL_STEP}.safetensors
  LOCAL_CONTEXT=${LOCAL_RESTART_ROOT}/step-${RESUME_STEP}.context_table.json
  rsync -a "$SOURCE_MODEL" "$SOURCE_CKPT"
  rsync -a "$SOURCE_CONTEXT" "$LOCAL_CONTEXT"
  echo "[resume] restart=${RESTART_COUNT} model_step=${MODEL_STEP} context_step=${RESUME_STEP}"
else
  echo "[resume] restart=${RESTART_COUNT} no complete recovery state; starting from BLM"
fi

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  -e "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"${LOCAL_MODEL}\"|" \
  -e "s|^  ckpt_path: .*|  ckpt_path: \"${SOURCE_CKPT}\"|" \
  -e "s|${SOURCE_DATA}|${LOCAL_DATA}|" \
  -e "s|^  save_steps: .*|  save_steps: 100|" \
  -e "s|^  checkpoint_save_minutes: .*|  checkpoint_save_minutes: 20|" \
  -e "s|^  checkpoint_keep_last: .*|  checkpoint_keep_last: 2|" \
  "$RUN_CONFIG"

if (( RESUME_STEP > 0 )); then
  sed -i "/^  grouped_context_structured_updates: 5500$/a\\
  grouped_context_resume_step: ${RESUME_STEP}\\
  grouped_context_resume_context_table: \"${LOCAL_CONTEXT}\"" "$RUN_CONFIG"
else
  sed -i "/^  grouped_context_structured_updates: 5500$/a\\
  grouped_context_resume_step: 0\\
  grouped_context_resume_context_table: null" "$RUN_CONFIG"
fi

state_tmp="$OUT_DIR/.recovery_state.tmp-${SLURM_JOB_ID}-${RESTART_COUNT}"
cat > "$state_tmp" <<EOF
job_id=${SLURM_JOB_ID}
restart_count=${RESTART_COUNT}
resume_step=${RESUME_STEP}
model_step=${MODEL_STEP}
source_model=${SOURCE_MODEL:-$LOCAL_BASE_CKPT}
source_context=${SOURCE_CONTEXT:-none}
output_directory=${OUT_DIR}
optimizer_state=reset_not_present_in_safetensors
EOF
mv "$state_tmp" "$OUT_DIR/recovery_state.txt"

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[start] job=${SLURM_JOB_ID} restart=${RESTART_COUNT} resume=${RESUME_STEP} output=${OUT_DIR}"
echo "[batch] per_gpu=18 global=72 balanced_env_chunks=36+36"
echo "[checkpoint] every_100_steps timed_20min keep_last=2 atomic_complete_required"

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

if [ ! -f "$OUT_DIR/step-5500.safetensors" ] \
  || [ ! -f "$OUT_DIR/step-5500.context_table.json" ] \
  || [ ! -f "$OUT_DIR/.step-5500.safetensors.complete" ]; then
  echo "Training exited without a complete final step-5500 model/context pair." >&2
  exit 5
fi
echo "[summary] completed=5500 output=${OUT_DIR}"

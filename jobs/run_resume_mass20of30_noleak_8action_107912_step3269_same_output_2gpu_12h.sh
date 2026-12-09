#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=massnl-a8-r3269
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=260G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_mass20of30_collision_noleak_mainview_full61_curriculum_c32_old_random_8action_stage1_4300.yaml
OUT_DIR=./outputs/mass20of30_collision_noleak_mainview_c32_oldrandom_8action_s1_107912
SOURCE_STEP=3269
TARGET_STEP=4300
SOURCE_CKPT=${OUT_DIR}/step-${SOURCE_STEP}.safetensors
SOURCE_TABLE=${OUT_DIR}/step-${SOURCE_STEP}.context_table.json

RUN_TAG=massnl_a8_resume_${SOURCE_STEP}_same_output
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml
LOCAL_ROOT=/tmp/${USER}/${RUN_TAG}_${SLURM_JOB_ID}
SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT=${LOCAL_ROOT}/step-${SOURCE_STEP}.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-${SOURCE_STEP}.context_table.json
MODEL_LOCK=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock

if [ ! -f "$SOURCE_CKPT" ] || [ ! -f "$SOURCE_TABLE" ]; then
  echo "Missing paired resume source: $SOURCE_CKPT / $SOURCE_TABLE" >&2
  exit 3
fi

mkdir -p logs/slurm tmp/run_configs "$OUT_DIR" "$LOCAL_ROOT" "$SHARED_TMP_ROOT"

# Preserve the known-good pair locally before same-directory checkpoint pruning begins.
rsync -a "$SOURCE_CKPT" "$LOCAL_CKPT"
rsync -a "$SOURCE_TABLE" "$LOCAL_TABLE"

# Job 107912 timed out after creating only the model side of step 3300. Keep it
# out of checkpoint discovery; this resumed run will recreate a paired step 3300.
if [ -f "$OUT_DIR/step-3300.safetensors" ] && [ ! -f "$OUT_DIR/step-3300.context_table.json" ]; then
  mkdir -p "$OUT_DIR/incomplete_checkpoints"
  mv "$OUT_DIR/step-3300.safetensors" \
    "$OUT_DIR/incomplete_checkpoints/step-3300.timeout-job107912.safetensors"
fi

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  fi
) 9>"$MODEL_LOCK"

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  -e "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"${LOCAL_MODEL}\"|" \
  -e "s|^  ckpt_path: .*|  ckpt_path: \"${LOCAL_CKPT}\"|" \
  -e "s|^  save_steps: .*|  save_steps: 120|" \
  -e "/^  grouped_context_structured_updates: 4300$/a\\
  grouped_context_resume_step: ${SOURCE_STEP}\\
  grouped_context_resume_context_table: \"${LOCAL_TABLE}\"" \
  "$RUN_CONFIG"

cat > "$OUT_DIR/resume_manifest_${SLURM_JOB_ID}.txt" <<EOF
source_job=107912
source_checkpoint=$SOURCE_CKPT
source_context_table=$SOURCE_TABLE
resume_step=$SOURCE_STEP
target_step=$TARGET_STEP
output_directory=$OUT_DIR
save_steps=120
checkpoint_keep_last=2
optimizer_state=reset_not_present_in_safetensors
incomplete_step_3300=quarantined_if_unpaired
EOF

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[resume] source_step=${SOURCE_STEP} target_step=${TARGET_STEP} output=${OUT_DIR} source_pair=${SOURCE_CKPT},${SOURCE_TABLE}"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 2 \
  --num_cpu_threads_per_process 8 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG" --find_unused_parameters

if [ ! -f "$OUT_DIR/step-${TARGET_STEP}.safetensors" ] || [ ! -f "$OUT_DIR/step-${TARGET_STEP}.context_table.json" ]; then
  echo "Training exited without required paired step-${TARGET_STEP} checkpoint." >&2
  exit 5
fi
echo "[summary] completed_step=${TARGET_STEP} checkpoint=$OUT_DIR/step-${TARGET_STEP}.safetensors context=$OUT_DIR/step-${TARGET_STEP}.context_table.json"

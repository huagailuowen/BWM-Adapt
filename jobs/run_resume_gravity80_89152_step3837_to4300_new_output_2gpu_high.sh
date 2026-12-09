#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=grav-r3837-4300
#SBATCH -p yejin
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=260G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_gravity80_full61_curriculum_c32_old_random_stage1_16300.yaml
SOURCE_OUT=outputs/gravity80_full61_c32_oldrandom_s1_89152
SOURCE_STEP=3837
TARGET_STEP=4300
SOURCE_CKPT=${SOURCE_OUT}/step-${SOURCE_STEP}.safetensors
SOURCE_TABLE=${SOURCE_OUT}/step-${SOURCE_STEP}.context_table.json

RUN_TAG=gravity80_full61_c32_oldrandom_resume89152_step3837_to4300
OUT_DIR=./outputs/${RUN_TAG}_${SLURM_JOB_ID}
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml
LOCAL_ROOT=/tmp/${USER}/${RUN_TAG}_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
LOCAL_CKPT=${LOCAL_ROOT}/step-${SOURCE_STEP}.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-${SOURCE_STEP}.context_table.json

if [ ! -f "$SOURCE_CKPT" ] || [ ! -f "$SOURCE_TABLE" ]; then
  echo "Missing paired resume source: $SOURCE_CKPT / $SOURCE_TABLE" >&2
  exit 3
fi

mkdir -p logs/slurm tmp/run_configs outputs "$OUT_DIR" "$LOCAL_ROOT" "$SHARED_ROOT"
rsync -a "$SOURCE_CKPT" "$LOCAL_CKPT"
rsync -a "$SOURCE_TABLE" "$LOCAL_TABLE"

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  else
    echo "[cache] reuse $LOCAL_MODEL"
  fi
) 9>"$MODEL_LOCK"

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e 's/16300/4300/g' \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  -e "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"${LOCAL_MODEL}\"|" \
  -e "s|^  ckpt_path: .*|  ckpt_path: \"${LOCAL_CKPT}\"|" \
  -e 's|^  save_steps: .*|  save_steps: 100|' \
  -e 's|^  checkpoint_save_minutes: .*|  checkpoint_save_minutes: 30|' \
  -e 's|^  checkpoint_keep_last: .*|  checkpoint_keep_last: 1|' \
  -e "/^  grouped_context_structured_updates: ${TARGET_STEP}$/a\\
  grouped_context_resume_step: ${SOURCE_STEP}\\
  grouped_context_resume_context_table: \"${LOCAL_TABLE}\"" \
  "$RUN_CONFIG"

grep -q "^  grouped_context_structured_updates: ${TARGET_STEP}$" "$RUN_CONFIG"
grep -q "^  grouped_context_resume_step: ${SOURCE_STEP}$" "$RUN_CONFIG"
grep -q '^  checkpoint_keep_last: 1$' "$RUN_CONFIG"

cat > "$OUT_DIR/resume_manifest.txt" <<EOF
source_output=$SOURCE_OUT
source_checkpoint=$SOURCE_CKPT
source_context_table=$SOURCE_TABLE
resume_step=$SOURCE_STEP
target_step=$TARGET_STEP
output_directory=$OUT_DIR
checkpoint_keep_last=1
optimizer_state=reset_not_present_in_safetensors
gpu_request=2_any_type
EOF

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN

echo "[resume] source_step=$SOURCE_STEP target_step=$TARGET_STEP output=$OUT_DIR"
.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 2 \
  --num_cpu_threads_per_process 8 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG" --find_unused_parameters

FINAL_CKPT=$OUT_DIR/step-${TARGET_STEP}.safetensors
FINAL_TABLE=$OUT_DIR/step-${TARGET_STEP}.context_table.json
if [ ! -f "$FINAL_CKPT" ] || [ ! -f "$FINAL_TABLE" ]; then
  echo "Training exited without final paired step-${TARGET_STEP} checkpoint." >&2
  exit 5
fi

find "$OUT_DIR" -maxdepth 1 -type f -name 'step-*.safetensors' ! -name "step-${TARGET_STEP}.safetensors" -delete
find "$OUT_DIR" -maxdepth 1 -type f -name 'step-*.context_table.json' ! -name "step-${TARGET_STEP}.context_table.json" -delete
find "$OUT_DIR" -maxdepth 1 -type f -name 'phase-step-*.context_table.json' -delete

echo "[summary] completed_step=$TARGET_STEP checkpoint=$FINAL_CKPT context=$FINAL_TABLE"

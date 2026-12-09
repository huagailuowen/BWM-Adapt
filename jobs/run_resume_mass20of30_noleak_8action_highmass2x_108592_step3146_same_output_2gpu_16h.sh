#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=massnl-hi2-r3146
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=260G
#SBATCH --time=16:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_mass20of30_collision_noleak_mainview_full61_curriculum_c32_old_random_8action_highmass2x_stage1_4300.yaml
OUT_DIR=./outputs/mass20of30_collision_noleak_mainview_c32_oldrandom_8action_highmass2x_s1_108592
SOURCE_STEP=3146
TARGET_STEP=4300
RESUME_ROOT=${OUT_DIR}/resume_sources/step-${SOURCE_STEP}
SOURCE_CKPT=${RESUME_ROOT}/step-${SOURCE_STEP}.safetensors
SOURCE_TABLE=${RESUME_ROOT}/step-${SOURCE_STEP}.context_table.json
SOURCE_COMPLETE=${RESUME_ROOT}/.step-${SOURCE_STEP}.safetensors.complete

RUN_TAG=massnl_highmass2x_resume_${SOURCE_STEP}_same_output
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml
LOCAL_ROOT=/tmp/${USER}/${RUN_TAG}_${SLURM_JOB_ID}
SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT=${LOCAL_ROOT}/step-${SOURCE_STEP}.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-${SOURCE_STEP}.context_table.json
MODEL_LOCK=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock

if [ ! -s "$SOURCE_CKPT" ] || [ ! -s "$SOURCE_TABLE" ] || [ ! -f "$SOURCE_COMPLETE" ]; then
  echo "Missing validated resume triplet: $SOURCE_CKPT / $SOURCE_TABLE / $SOURCE_COMPLETE" >&2
  exit 3
fi

mkdir -p logs/slurm tmp/run_configs "$OUT_DIR" "$LOCAL_ROOT" "$SHARED_TMP_ROOT"

# Prevent two resumed trainers from writing to the same output directory.
exec 8>"$OUT_DIR/.training.lock"
if ! flock -n 8; then
  echo "Another resumed trainer owns $OUT_DIR/.training.lock" >&2
  exit 4
fi

# Copy the protected pair to node-local storage before checkpoint pruning starts.
rsync -a --partial "$SOURCE_CKPT" "$LOCAL_CKPT"
rsync -a "$SOURCE_TABLE" "$LOCAL_TABLE"
if [ "$(stat -c %s "$SOURCE_CKPT")" != "$(stat -c %s "$LOCAL_CKPT")" ]; then
  echo "Node-local checkpoint size mismatch" >&2
  exit 5
fi
cmp -s "$SOURCE_TABLE" "$LOCAL_TABLE" || {
  echo "Node-local context table mismatch" >&2
  exit 6
}

# Validate the node-local safetensors header and the complete 20x32 context table.
.venv/bin/python - "$LOCAL_CKPT" "$LOCAL_TABLE" <<'PY'
import json
import math
import sys

from safetensors import safe_open

checkpoint_path, table_path = sys.argv[1:]
with safe_open(checkpoint_path, framework="pt", device="cpu") as handle:
    keys = list(handle.keys())
if not keys:
    raise RuntimeError("Resume checkpoint contains no tensors")

with open(table_path, "r", encoding="utf-8") as handle:
    payload = json.load(handle)
records = payload.get("records", [])
if len(records) != 20:
    raise RuntimeError(f"Expected 20 context records, found {len(records)}")
for index, record in enumerate(records):
    context = record.get("context")
    flat = [float(value) for row in context for value in row]
    if len(flat) != 32 or not all(math.isfinite(value) for value in flat):
        raise RuntimeError(f"Invalid C32 record at index {index}")
print(f"[resume_preflight] tensors={len(keys)} context_records={len(records)} context_dim=32")
PY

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
  "$RUN_CONFIG"

if grep -q '^  grouped_context_resume_step:' "$RUN_CONFIG"; then
  sed -i \
    -e "s|^  grouped_context_resume_step:.*|  grouped_context_resume_step: ${SOURCE_STEP}|" \
    -e "s|^  grouped_context_resume_context_table:.*|  grouped_context_resume_context_table: \"${LOCAL_TABLE}\"|" \
    "$RUN_CONFIG"
else
  sed -i "/^  grouped_context_structured_updates: 4300$/a\\
  grouped_context_resume_step: ${SOURCE_STEP}\\
  grouped_context_resume_context_table: \"${LOCAL_TABLE}\"\\
  grouped_context_protected_checkpoint_steps: \"${SOURCE_STEP}\"" "$RUN_CONFIG"
fi

cat > "$OUT_DIR/resume_manifest_${SLURM_JOB_ID}.txt" <<EOF
source_job=108592
source_checkpoint=$SOURCE_CKPT
source_context_table=$SOURCE_TABLE
source_complete_marker=$SOURCE_COMPLETE
resume_step=$SOURCE_STEP
target_step=$TARGET_STEP
output_directory=$OUT_DIR
base_config=$BASE_CONFIG
environment_weight_threshold_kg=0.25
environment_weight_multiplier=2.0
friction_groups_per_update=4
actions_per_update=8
global_effective_batch=64
optimizer_state=reset_not_present_in_safetensors
resume_source_protected_from_root_checkpoint_pruning=true
EOF

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[resume] source_job=108592 source_step=${SOURCE_STEP} target_step=${TARGET_STEP} output=${OUT_DIR} source_pair=${SOURCE_CKPT},${SOURCE_TABLE}"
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

if [ ! -f "$OUT_DIR/step-${TARGET_STEP}.safetensors" ] \
  || [ ! -f "$OUT_DIR/step-${TARGET_STEP}.context_table.json" ] \
  || [ ! -f "$OUT_DIR/.step-${TARGET_STEP}.safetensors.complete" ]; then
  echo "Training exited without required complete paired step-${TARGET_STEP} checkpoint." >&2
  exit 7
fi
echo "[summary] completed_step=${TARGET_STEP} checkpoint=$OUT_DIR/step-${TARGET_STEP}.safetensors context=$OUT_DIR/step-${TARGET_STEP}.context_table.json"

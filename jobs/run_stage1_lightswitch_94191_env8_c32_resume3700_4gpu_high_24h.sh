#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls8-r3700
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_lightswitch_randominitial_absolute_eef_environment8_c32_model300_alternating200_independent_windows_stage1_16300.yaml
FROZEN_ROOT=outputs/frozen_eval_checkpoints/94191/final_model3500_context3700
SOURCE_CKPT=$FROZEN_ROOT/model-step-3500.safetensors
SOURCE_TABLE=$FROZEN_ROOT/context-step-3700.context_table.json
SOURCE_MODEL_STEP=3500
RESUME_STEP=3700
TARGET_UPDATES=16300
RUN_TAG=lightswitch_randominitial_abs_eef_env8_c32_lr02_alt200_resume3700_pergpu3x6_high4gpu
OUT_DIR=./outputs/${RUN_TAG}_${SLURM_JOB_ID}
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml
LOCAL_ROOT=/tmp/${USER}/${RUN_TAG}_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/model-step-3500.safetensors
LOCAL_TABLE=$LOCAL_ROOT/context-step-3700.context_table.json

[[ -s "$SOURCE_CKPT" ]] || { echo "Missing frozen model: $SOURCE_CKPT" >&2; exit 3; }
[[ -s "$SOURCE_TABLE" ]] || { echo "Missing frozen context table: $SOURCE_TABLE" >&2; exit 3; }
mkdir -p logs/slurm tmp/run_configs outputs "$OUT_DIR" "$LOCAL_ROOT" "$SHARED_ROOT"

(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" ]]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$SHARED_ROOT/Wan2.2-TI2V-5B.lock"

rsync -a "$SOURCE_CKPT" "$LOCAL_CKPT"
rsync -a "$SOURCE_TABLE" "$LOCAL_TABLE"

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i -E \
  -e "s#^  model_paths:.*#  model_paths: \"${LOCAL_MODEL}\"#" \
  -e "s#^  output_path:.*#  output_path: \"${OUT_DIR}\"#" \
  -e "s#^  ckpt_path:.*#  ckpt_path: \"${LOCAL_CKPT}\"#" \
  "$RUN_CONFIG"

if grep -q '^  grouped_context_resume_context_table:' "$RUN_CONFIG"; then
  sed -i -E \
    -e "s#^  grouped_context_resume_context_table:.*#  grouped_context_resume_context_table: \"${LOCAL_TABLE}\"#" \
    -e "s#^  grouped_context_resume_step:.*#  grouped_context_resume_step: ${RESUME_STEP}#" \
    "$RUN_CONFIG"
else
  sed -i "/^  grouped_context_stratify_field:/a\\
  grouped_context_resume_context_table: \"${LOCAL_TABLE}\"\\
  grouped_context_resume_step: ${RESUME_STEP}" "$RUN_CONFIG"
fi

# A self-describing handoff pair. The frozen source remains outside checkpoint pruning.
ln -sfn "$(readlink -f "$SOURCE_CKPT")" "$OUT_DIR/step-3700.safetensors"
ln -sfn "$(readlink -f "$SOURCE_TABLE")" "$OUT_DIR/step-3700.context_table.json"

cat > "$OUT_DIR/resume_manifest.txt" <<EOF
source_job=94191
source_model_checkpoint=$(readlink -f "$SOURCE_CKPT")
source_model_step=$SOURCE_MODEL_STEP
source_context_table=$(readlink -f "$SOURCE_TABLE")
resume_step=$RESUME_STEP
target_updates=$TARGET_UPDATES
first_resumed_step=3701
first_resumed_phase=model
optimizer_state=fresh_not_available_in_safetensors
output_directory=$OUT_DIR
source_directory_access=read_only
EOF

PORT=$(.venv/bin/python - <<'PY'
import socket

s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[resume] source_job=94191 model_step=3500 context_step=3700 resume_step=3700 target=16300 output=$OUT_DIR"
echo "[batch] per_gpu_environments=3 chunks_per_environment=6 per_gpu_microbatches=18 world_size=4"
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

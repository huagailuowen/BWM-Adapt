#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=mf-c32-r90971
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

BASE_CONFIG=configs/train/train_mass_friction100_joint_full61_curriculum_c32_old_random_4gpu_4env6action_add12_newlr009_stage1_9300.yaml
SOURCE_OUT=outputs/mass_friction100_c32_oldrandom_4h200_pergpu4e6a_add12_newlr009_90971
RUN_TAG=mass_friction100_c32_oldrandom_4h200_pergpu4e6a_add12_newlr009_resume90971_latestpair
OUT_DIR=./outputs/${RUN_TAG}_${SLURM_JOB_ID}
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml
LOCAL_ROOT=/tmp/${USER}/${RUN_TAG}_${SLURM_JOB_ID}
SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock

IFS=$'\t' read -r SOURCE_STEP SOURCE_CKPT SOURCE_TABLE < <(
  .venv/bin/python - "$SOURCE_OUT" <<'PY'
import re
import sys
from pathlib import Path

source = Path(sys.argv[1])
pairs = []
for checkpoint in source.glob("step-*.safetensors"):
    match = re.fullmatch(r"step-(\d+)\.safetensors", checkpoint.name)
    if match is None:
        continue
    step = int(match.group(1))
    table = source / f"step-{step}.context_table.json"
    if table.is_file():
        pairs.append((step, checkpoint, table))
if not pairs:
    raise SystemExit(f"No paired model/context checkpoint found in {source}")
step, checkpoint, table = max(pairs, key=lambda item: item[0])
print(f"{step}\t{checkpoint}\t{table}")
PY
)

LOCAL_CKPT=${LOCAL_ROOT}/step-${SOURCE_STEP}.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-${SOURCE_STEP}.context_table.json

case "$OUT_DIR" in
  "$SOURCE_OUT"|"$SOURCE_OUT"/*)
    echo "Refusing to write resume output inside source directory: $OUT_DIR" >&2
    exit 4
    ;;
esac

mkdir -p logs/slurm tmp/run_configs outputs "$OUT_DIR" "$LOCAL_ROOT" "$SHARED_TMP_ROOT"
rsync -a "$SOURCE_CKPT" "$LOCAL_CKPT"
rsync -a "$SOURCE_TABLE" "$LOCAL_TABLE"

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
  -e "/^  grouped_context_structured_updates: 9300$/a\\
  grouped_context_resume_step: ${SOURCE_STEP}\\
  grouped_context_resume_context_table: \"${LOCAL_TABLE}\"" \
  "$RUN_CONFIG"

cat > "$OUT_DIR/resume_manifest.txt" <<EOF
source_job=90971
source_output=$SOURCE_OUT
source_checkpoint=$SOURCE_CKPT
source_context_table=$SOURCE_TABLE
resume_step=$SOURCE_STEP
target_step=9300
output_directory=$OUT_DIR
selection_rule=largest_step_with_both_safetensors_and_context_table
source_directory_access=read_only
optimizer_state=reset_not_present_in_safetensors
EOF

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[resume] source_job=90971 source_step=${SOURCE_STEP} source=${SOURCE_OUT} output=${OUT_DIR} target_step=9300 per_gpu_envs=4 per_env_actions=6 per_gpu_microbatches=24 global_effective_batch=96"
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

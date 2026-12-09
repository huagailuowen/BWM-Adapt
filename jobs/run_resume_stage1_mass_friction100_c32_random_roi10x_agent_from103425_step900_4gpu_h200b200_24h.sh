#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=mf-roi-r900-4g
#SBATCH -p yejin
#SBATCH --gres=gpu:4
#SBATCH --constraint=hopper|blackwell
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_mass_friction100_joint_full61_curriculum_c32_old_random_roi10x_agent_4gpu_4env6action_add12_newlr009_stage1_9300.yaml
SOURCE_JOB=103425
SOURCE_STEP=900
SOURCE_OUT=outputs/mass_friction100_c32_oldrandom_roi10x_agent_4gpu_h200b200_pergpu4e6a_add12_newlr009_103425
SOURCE_CKPT=${SOURCE_OUT}/step-${SOURCE_STEP}.safetensors
SOURCE_TABLE=${SOURCE_OUT}/step-${SOURCE_STEP}.context_table.json

RUN_TAG=mass_friction100_c32_oldrandom_roi10x_agent_4gpu_h200b200_pergpu4e6a_add12_newlr009_resume103425_step900
OUT_DIR=${SOURCE_OUT}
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
source_job=${SOURCE_JOB}
source_output=${SOURCE_OUT}
source_checkpoint=${SOURCE_CKPT}
source_context_table=${SOURCE_TABLE}
resume_step=${SOURCE_STEP}
target_step=9300
output_directory=${OUT_DIR}
source_directory_access=continued_in_place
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

echo "[resume] source_job=${SOURCE_JOB} source_step=${SOURCE_STEP} source=${SOURCE_OUT} output=${OUT_DIR} gpus=4 type=H200_or_B200 target_step=9300 per_gpu_envs=4 per_env_actions=6 global_effective_batch=96 roi_weight=10"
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

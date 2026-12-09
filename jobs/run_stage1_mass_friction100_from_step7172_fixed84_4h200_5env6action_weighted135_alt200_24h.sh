#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=mf-r7172-w135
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

BASE_CONFIG=configs/train/train_mass_friction100_from_step7172_fixed84_c32_4gpu_5env6action_weighted135_alternating200_stage1_12000.yaml
SOURCE_DIR=outputs/checkpoint_backups/mass_friction100_resume91267_step7172_independent_20260809
SOURCE_CKPT=${SOURCE_DIR}/step-7172.safetensors
SOURCE_TABLE=${SOURCE_DIR}/step-7172.context_table.json
RUN_TAG=mass_friction100_from_step7172_fixed84_c32_weighted135_4h200_pergpu5e6a_alt200
OUT_DIR=./outputs/${RUN_TAG}_${SLURM_JOB_ID}
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml
LOCAL_ROOT=/tmp/${USER}/${RUN_TAG}_${SLURM_JOB_ID}
SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock
LOCAL_CKPT=${LOCAL_ROOT}/step-7172.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-7172.context_table.json

ORIGINAL_MODEL=outputs/mass_friction100_c32_oldrandom_4h200_pergpu4e6a_add12_newlr009_resume90971_latestpair_91267/step-7172.safetensors
EXPECTED_MODEL_SIZE=11609931576
if [ ! -f "$SOURCE_CKPT" ] || [ ! -f "$SOURCE_TABLE" ]; then
  echo "Protected step-7172 input pair is incomplete: $SOURCE_DIR" >&2
  exit 3
fi
if [ "$(stat -c %s "$SOURCE_CKPT")" -ne "$EXPECTED_MODEL_SIZE" ]; then
  echo "Protected step-7172 model has an unexpected size" >&2
  exit 4
fi
if [ "$(stat -c %i "$SOURCE_CKPT")" = "$(stat -c %i "$ORIGINAL_MODEL")" ]; then
  echo "Protected resume model unexpectedly shares the original inode" >&2
  exit 5
fi
if [ -w "$SOURCE_CKPT" ] || [ -w "$SOURCE_TABLE" ]; then
  echo "Protected step-7172 inputs must be read-only" >&2
  exit 6
fi
case "$OUT_DIR" in
  "$SOURCE_DIR"|"$SOURCE_DIR"/*)
    echo "Refusing to write inside protected source directory: $OUT_DIR" >&2
    exit 7
    ;;
esac

mkdir -p logs/slurm tmp/run_configs outputs "$OUT_DIR" "$LOCAL_ROOT" "$SHARED_TMP_ROOT"
rsync -a "$SOURCE_CKPT" "$LOCAL_CKPT"
rsync -a "$SOURCE_TABLE" "$LOCAL_TABLE"
if [ "$(stat -c %s "$LOCAL_CKPT")" -ne "$EXPECTED_MODEL_SIZE" ]; then
  echo "Node-local step-7172 copy is incomplete" >&2
  exit 8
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
  -e "s|^  grouped_context_resume_context_table: .*|  grouped_context_resume_context_table: \"${LOCAL_TABLE}\"|" \
  "$RUN_CONFIG"

cat > "$OUT_DIR/resume_manifest.txt" <<EOF
source_checkpoint=$SOURCE_CKPT
source_context_table=$SOURCE_TABLE
resume_step=7172
target_step=12000
active_environment_count=84
schedule=model_200_and_all_context_200_alternating
per_gpu_environments=5
per_environment_actions=6
per_gpu_microbatches=30
global_effective_batch=120
action_sampling_mode=weighted_environment_actions
action_weight_source=environment_action_sampling_weights.csv
action_weight_contrast=1.35
action_weight_relative_bounds=0.6_to_2.35
source_directory_access=read_only_backup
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

echo "[resume] source_step=7172 output=${OUT_DIR} target_step=12000 fixed_active=84 per_gpu_envs=5 per_env_actions=6 global_effective_batch=120"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 NCCL_DEBUG=WARN

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu --num_machines 1 --num_processes 4 \
  --num_cpu_threads_per_process 8 --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG" --find_unused_parameters

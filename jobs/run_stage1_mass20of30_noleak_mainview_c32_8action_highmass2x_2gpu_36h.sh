#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=massnl-a8-hi2
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=260G
#SBATCH --time=1-00:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_mass20of30_collision_noleak_mainview_full61_curriculum_c32_old_random_8action_highmass2x_stage1_4300.yaml
RUN_TAG=mass20of30_collision_noleak_mainview_c32_oldrandom_8action_highmass2x_s1
OUT_DIR=./outputs/${RUN_TAG}_${SLURM_JOB_ID}
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml

SOURCE_MODEL=models/Wan2.2-TI2V-5B
SOURCE_CKPT=ckpt/BLM/step-12000.safetensors
SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT=${SHARED_TMP_ROOT}/ckpt/BLM/step-12000.safetensors
MODEL_LOCK=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock
CKPT_LOCK=${SHARED_TMP_ROOT}/BLM-step-12000.lock

if [ ! -d "$SOURCE_MODEL" ] || [ ! -f "$SOURCE_CKPT" ]; then
  echo "Missing base model or BWM checkpoint: $SOURCE_MODEL / $SOURCE_CKPT" >&2
  exit 3
fi

mkdir -p logs/slurm tmp/run_configs outputs "$OUT_DIR" "$SHARED_TMP_ROOT" "$(dirname "$LOCAL_CKPT")"

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a "$SOURCE_MODEL/" "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  fi
) 9>"$MODEL_LOCK"

(
  flock 9
  if [ ! -f "${LOCAL_CKPT}.copy_complete" ] || [ ! -f "$LOCAL_CKPT" ]; then
    rsync -a "$SOURCE_CKPT" "$LOCAL_CKPT"
    touch "${LOCAL_CKPT}.copy_complete"
  fi
) 9>"$CKPT_LOCK"

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  -e "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"${LOCAL_MODEL}\"|" \
  -e "s|^  ckpt_path: .*|  ckpt_path: \"${LOCAL_CKPT}\"|" \
  "$RUN_CONFIG"

cat > "$OUT_DIR/run_manifest.txt" <<EOF
base_checkpoint=$SOURCE_CKPT
target_step=4300
environment_weight_threshold_kg=0.25
environment_weight_multiplier=2.0
friction_groups_per_update=4
actions_per_update=8
global_effective_batch=64
model_checkpoint_steps=1300,2300,3300,4300
phase_end_context_tables=true
periodic_save_steps=1000
checkpoint_keep_last=2
EOF

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[start] output=${OUT_DIR} target=4300 high_mass_threshold=0.25 high_mass_weight=2 actions=8"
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

if [ ! -f "$OUT_DIR/step-4300.safetensors" ] || [ ! -f "$OUT_DIR/step-4300.context_table.json" ]; then
  echo "Training exited without required paired step-4300 checkpoint." >&2
  exit 5
fi
echo "[summary] completed_step=4300 checkpoint=$OUT_DIR/step-4300.safetensors context=$OUT_DIR/step-4300.context_table.json"

#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=mf-c32-roi10-hb4x96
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
RUN_TAG=mass_friction100_c32_oldrandom_roi10x_agent_4gpu_h200b200_pergpu4e6a_add12_newlr009
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml
OUT_DIR=./outputs/${RUN_TAG}_${SLURM_JOB_ID}
SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT_PATH=${SHARED_TMP_ROOT}/ckpt/BLM/step-12000.safetensors
MODEL_LOCK=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock
CKPT_LOCK=${SHARED_TMP_ROOT}/ckpt.lock

mkdir -p logs/slurm tmp/run_configs outputs "$OUT_DIR" "$SHARED_TMP_ROOT"
cp "$BASE_CONFIG" "$RUN_CONFIG"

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
  if [ ! -f "${LOCAL_CKPT_PATH}.copy_complete" ] || [ ! -f "$LOCAL_CKPT_PATH" ]; then
    mkdir -p "$(dirname "$LOCAL_CKPT_PATH")"
    rsync -a ckpt/ "${SHARED_TMP_ROOT}/ckpt/"
    touch "${LOCAL_CKPT_PATH}.copy_complete"
  fi
) 8>"$CKPT_LOCK"

sed -i \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  -e "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"${LOCAL_MODEL}\"|" \
  -e "s|ckpt/BLM/step-12000.safetensors|${LOCAL_CKPT_PATH}|" \
  "$RUN_CONFIG"

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[start] job=${SLURM_JOB_ID} output=${OUT_DIR} gpus=4 type=H200_or_B200 per_gpu_envs=4 per_env_actions=6 per_gpu_microbatches=24 global_effective_batch=96 curriculum_initial=12 curriculum_add=12 new_context_lr=0.09 roi=agent_fixed_polygon roi_weight=10"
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

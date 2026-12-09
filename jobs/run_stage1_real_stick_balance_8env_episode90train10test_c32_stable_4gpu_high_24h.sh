#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=stickbal-holdout
#SBATCH -p yejin
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_real_stick_balance_8env_120raw_stride3_80lift_episode90train10test_c32_random_stable_4gpu_3env6action_stage1_5500.yaml
RUN_TAG=real_stick_balance_8env_120raw_stride3_80lift_episode90train10test_c32_random_stable_4gpu_3env6action_stage1_5500
RUN_CONFIG=tmp/run_configs/${RUN_TAG}_${SLURM_JOB_ID}.yaml
OUT_DIR=./outputs/${RUN_TAG}_${SLURM_JOB_ID}
SOURCE_DATA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/stick_balance
SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT_PATH=${SHARED_TMP_ROOT}/ckpt/BLM/step-12000.safetensors
LOCAL_DATA=${SHARED_TMP_ROOT}/datasets_real/stick_balance_20260810
MODEL_LOCK=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock
CKPT_LOCK=${SHARED_TMP_ROOT}/ckpt.lock
DATA_LOCK=${SHARED_TMP_ROOT}/real_stick_balance_20260810.lock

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
    rsync -a ckpt/BLM/ "$(dirname "$LOCAL_CKPT_PATH")/"
    touch "${LOCAL_CKPT_PATH}.copy_complete"
  fi
) 8>"$CKPT_LOCK"

(
  flock 7
  mkdir -p "$LOCAL_DATA"
  rsync -a --delete --exclude='*Old*' "$SOURCE_DATA/" "$LOCAL_DATA/"
) 7>"$DATA_LOCK"

sed -i \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  -e "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"${LOCAL_MODEL}\"|" \
  -e "s|ckpt/BLM/step-12000.safetensors|${LOCAL_CKPT_PATH}|" \
  -e "s|${SOURCE_DATA}|${LOCAL_DATA}|" \
  "$RUN_CONFIG"

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[start] job=${SLURM_JOB_ID} output=${OUT_DIR} gpus=4 priority=high type=any"
echo "[data] episode-level 90/10 split; 24 held-out episodes never used for train/validation; raw_span=120 stride=3 model_frames=41"
echo "[sampling] per env: uniformly choose 6 episodes, then choose lift/general=0.8/0.2, then choose a chunk; global=72"
echo "[schedule] model1-300; insertion cycles301-1300,1301-2300; then C200/model200"
echo "[stability] new_c_lr=0.075 post2300_c_lr=0.015 c_phase_radius=0.4 model_phase_warmup=30"
echo "[validation] fixed samples+timestep+noise every100 steps"
echo "[checkpoints] keep_latest=2 plus permanently protected step2300"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16
export NCCL_DEBUG=WARN
export BWM_LOCAL_CHECKPOINT_ROOT=/tmp/${USER}/bwm_grouped_checkpoints/${SLURM_JOB_ID}

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 4 \
  --num_cpu_threads_per_process 16 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG" --find_unused_parameters

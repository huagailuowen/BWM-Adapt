#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pb30bgm1rc32
#SBATCH -p yejin
#SBATCH --gres=gpu:b200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

BASE_CONFIG=configs/train/train_push_box_matchedphysics30bg_middlefric_directrandomc32_stage1_1200_4gpu.yaml
RUN_TAG=push_box_matchedphysics30bg_middlefric_directrandomc32_stage1_1200_pergpu18
RUN_CONFIG=tmp/run_configs/"$RUN_TAG"_"$SLURM_JOB_ID".yaml
OUT_DIR="$REPO"/outputs/"$RUN_TAG"_"$SLURM_JOB_ID"
SHARED_TMP_ROOT=/tmp/"$USER"/bwm_shared_cache
LOCAL_MODEL="$SHARED_TMP_ROOT"/Wan2.2-TI2V-5B
LOCAL_CKPT_PATH="$SHARED_TMP_ROOT"/ckpt/BLM/step-12000.safetensors
MODEL_LOCK="$SHARED_TMP_ROOT"/Wan2.2-TI2V-5B.lock
CKPT_LOCK="$SHARED_TMP_ROOT"/ckpt.lock

mkdir -p logs/slurm tmp/run_configs "$OUT_DIR" "$SHARED_TMP_ROOT"
cp "$BASE_CONFIG" "$RUN_CONFIG"

(
  flock 9
  if [ ! -f "$LOCAL_MODEL/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL"/
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$MODEL_LOCK"

(
  flock 8
  if [ ! -f "$LOCAL_CKPT_PATH.copy_complete" ] || [ ! -f "$LOCAL_CKPT_PATH" ]; then
    mkdir -p "$(dirname "$LOCAL_CKPT_PATH")"
    rsync -a ckpt/BLM/ "$(dirname "$LOCAL_CKPT_PATH")"/
    touch "$LOCAL_CKPT_PATH.copy_complete"
  fi
) 8>"$CKPT_LOCK"

latest_step=0
latest_state=""
for state_dir in "$OUT_DIR"/step-*.training_state; do
  [ -d "$state_dir" ] || continue
  [ -f "$state_dir/.complete" ] || continue
  step=${state_dir##*/step-}
  step=${step%.training_state}
  [ -f "$OUT_DIR/.step-$step.paired.complete" ] || continue
  if [[ "$step" =~ ^[0-9]+$ ]] && (( step > latest_step )); then
    latest_step=$step
    latest_state=$state_dir
  fi
done

INITIAL_CKPT="$LOCAL_CKPT_PATH"
if (( latest_step > 0 )); then
  INITIAL_CKPT="$OUT_DIR/step-$latest_step.safetensors"
  [ -s "$INITIAL_CKPT" ]
fi

sed -i \
  -e "s|^  output_path: .*|  output_path: \"$OUT_DIR\"|" \
  -e "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"$LOCAL_MODEL\"|" \
  -e "s|^  ckpt_path: .*|  ckpt_path: $INITIAL_CKPT|" \
  -e "s|^  grouped_context_direct_random_resume_state: .*|  grouped_context_direct_random_resume_state: ${latest_state:-null}|" \
  "$RUN_CONFIG"

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[start] job=$SLURM_JOB_ID output=$OUT_DIR resume_step=$latest_step"
echo "[data] friction=0.10 episodes=300 frames=65-105 sampling=uniform_random"
echo "[batch] local=18 global=72 direct_C32=Uniform(0,1)"
echo "[checkpoint] permanent paired model+optimizer+scheduler+RNG at steps 400,800,1200"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16
export NCCL_DEBUG=WARN
export BWM_LOCAL_CHECKPOINT_ROOT=/tmp/"$USER"/bwm_direct_random_checkpoints/"$SLURM_JOB_ID"

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 4 \
  --num_cpu_threads_per_process 16 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG" --find_unused_parameters

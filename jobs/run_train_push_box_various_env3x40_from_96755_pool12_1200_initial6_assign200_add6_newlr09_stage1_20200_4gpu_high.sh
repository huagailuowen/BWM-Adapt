#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwm_3env_pool12_1200
#SBATCH -p yejin
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=700G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

: "${SOURCE_JOB:?SOURCE_JOB must be exported by sbatch}"
SOURCE_OUT="$REPO/outputs/push_box_matchedphysics30bg_middlefric_pool12c32_stage1_1200_pergpu18_$SOURCE_JOB"
SOURCE_CKPT="$SOURCE_OUT/step-1200.safetensors"
SOURCE_STATE="$SOURCE_OUT/step-1200.training_state"
SOURCE_PAIR_MARKER="$SOURCE_OUT/.step-1200.paired.complete"
[ -f "$SOURCE_PAIR_MARKER" ]
[ -s "$SOURCE_CKPT" ]
[ -f "$SOURCE_STATE/.complete" ]
[ -f "$SOURCE_STATE/context_pool.pt" ]

BASE_CONFIG=configs/train/train_push_box_various_env3x40_10action_65_105_from_pool12_30bg1200_initial6_assign200_add6_newlr09_stage1_20200_4gpu.yaml
RUN_TAG=push_box_various_env3x40_10action_65_105_from_pool12_30bg1200_initial6_assign200_add6_newlr09_stage1_20200
RUN_CONFIG=tmp/run_configs/"$RUN_TAG"_"$SLURM_JOB_ID".yaml
OUT_DIR="$REPO/outputs/$RUN_TAG"_"$SLURM_JOB_ID"
SHARED_TMP_ROOT=/tmp/"$USER"/bwm_shared_cache
LOCAL_MODEL="$SHARED_TMP_ROOT"/Wan2.2-TI2V-5B
LOCAL_SOURCE="$SHARED_TMP_ROOT"/pool12_pretrain_"$SOURCE_JOB"
LOCAL_CKPT="$LOCAL_SOURCE"/step-1200.safetensors
LOCAL_STATE="$LOCAL_SOURCE"/step-1200.training_state
MODEL_LOCK="$SHARED_TMP_ROOT"/Wan2.2-TI2V-5B.lock
SOURCE_LOCK="$SHARED_TMP_ROOT"/pool12_pretrain_"$SOURCE_JOB".lock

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
  if [ ! -f "$LOCAL_SOURCE/.copy_complete" ]; then
    rm -rf "$LOCAL_SOURCE"
    mkdir -p "$LOCAL_SOURCE"
    rsync -a "$SOURCE_CKPT" "$LOCAL_CKPT"
    rsync -a "$SOURCE_STATE" "$LOCAL_SOURCE"/
    touch "$LOCAL_SOURCE/.copy_complete"
  fi
) 8>"$SOURCE_LOCK"

LOCAL_CHECKPOINT_ROOT=/tmp/"$USER"/bwm_grouped_checkpoints/"$SLURM_JOB_ID"
sed -i \
  -e "s|^  output_path: .*|  output_path: \"$OUT_DIR\"|" \
  -e "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"$LOCAL_MODEL\"|" \
  -e "s|^  ckpt_path: .*|  ckpt_path: $LOCAL_CKPT|" \
  -e "s|^  grouped_context_initialize_optimizer_state: .*|  grouped_context_initialize_optimizer_state: $LOCAL_STATE|" \
  -e "s|^  grouped_context_local_checkpoint_root: .*|  grouped_context_local_checkpoint_root: $LOCAL_CHECKPOINT_ROOT|" \
  "$RUN_CONFIG"

sed -i -e "s|^  grouped_context_initial_context_pool_path: .*|  grouped_context_initial_context_pool_path: $LOCAL_STATE/context_pool.pt|" "$RUN_CONFIG"

PORT=$(.venv/bin/python - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[source] read_only_output=$SOURCE_OUT model_step=1200 optimizer=loaded"
echo "[target] output=$OUT_DIR initial_envs=6 assignment_model_steps=200 add_envs=6 cycle_steps=1000 total_steps=5200"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16
export NCCL_DEBUG=WARN

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 4 \
  --num_cpu_threads_per_process 16 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage1_grouped_context.py --config "$RUN_CONFIG" --find_unused_parameters

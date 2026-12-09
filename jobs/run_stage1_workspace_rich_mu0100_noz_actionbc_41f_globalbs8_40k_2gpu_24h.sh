#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=wsrich-bc8-40k
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=1-00:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
CONFIG=$ROOT/configs/train/train_workspace_rich_mu0100_noz_actionbc_41f_globalbs8_40k_2gpu.yaml
CACHE_ROOT=/tmp/$USER/bwm_shared_cache
MODEL_SOURCE=$ROOT/models/Wan2.2-TI2V-5B
MODEL_LOCAL=$CACHE_ROOT/Wan2.2-TI2V-5B
CKPT_SOURCE=$ROOT/ckpt/BLM/step-12000.safetensors
CKPT_LOCAL=$CACHE_ROOT/ckpt/BLM/step-12000.safetensors
RUN_CONFIG=$ROOT/tmp/run_configs/workspace_rich_mu0100_noz_bc8_40k_$SLURM_JOB_ID.yaml
OUT_DIR=$ROOT/outputs/workspace_rich_mu0100_noz_actionbc_41f_globalbs8_40k_2gpu_$SLURM_JOB_ID

cd "$ROOT"
mkdir -p "$CACHE_ROOT" "$(dirname "$CKPT_LOCAL")" tmp/run_configs logs/slurm outputs

(
  flock 9
  if [ ! -f "$MODEL_LOCAL/.copy_complete" ]; then
    mkdir -p "$MODEL_LOCAL"
    rsync -a "$MODEL_SOURCE/" "$MODEL_LOCAL/"
    touch "$MODEL_LOCAL/.copy_complete"
  fi
) 9>"$CACHE_ROOT/Wan2.2-TI2V-5B.lock"

(
  flock 8
  if [ ! -f "$CKPT_LOCAL.copy_complete" ] || [ ! -f "$CKPT_LOCAL" ]; then
    rsync -a "$CKPT_SOURCE" "$CKPT_LOCAL"
    touch "$CKPT_LOCAL.copy_complete"
  fi
) 8>"$CACHE_ROOT/ckpt.lock"

sed \
  -e "s|models/Wan2.2-TI2V-5B|$MODEL_LOCAL|g" \
  -e "s|ckpt/BLM/step-12000.safetensors|$CKPT_LOCAL|g" \
  -e "s|__JOB_ID__|$SLURM_JOB_ID|g" \
  "$CONFIG" > "$RUN_CONFIG"

PORT=$((20000 + SLURM_JOB_ID % 20000))
echo "[start] output=$OUT_DIR chunks=4603 frames=41 stride=40 local_batch=4 ranks=2 effective_global_batch=8 target_updates=about40300"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

exec "$ROOT/.venv/bin/python" -m accelerate.commands.launch \
  --num_machines 1 \
  --num_processes 2 \
  --num_cpu_threads_per_process 16 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  "$ROOT/scripts/train.py" \
  --config "$RUN_CONFIG" \
  --frame_stride 1

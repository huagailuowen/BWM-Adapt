#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls-red-bc8
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --time=1-00:00:00
#SBATCH --no-requeue
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

ROOT=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
CONFIG=$ROOT/configs/train/train_lightswitch_fixedclose_nopause_redonly_noz_actionbc_truebs8_stride3_40k_1gpu.yaml
CACHE_ROOT=/tmp/$USER/bwm_shared_cache
MODEL_SOURCE=$ROOT/models/Wan2.2-TI2V-5B
MODEL_LOCAL=$CACHE_ROOT/Wan2.2-TI2V-5B
CKPT_SOURCE=$ROOT/ckpt/BLM/step-12000.safetensors
CKPT_LOCAL=$CACHE_ROOT/ckpt/BLM/step-12000.safetensors
RUN_CONFIG=$ROOT/tmp/run_configs/lightswitch_redonly_noz_truebs8_stride3_40k_$SLURM_JOB_ID.yaml
OUT_DIR=$ROOT/outputs/lightswitch_fixedclose_redonly_noz_truebs8_stride3_40k_1gpu_$SLURM_JOB_ID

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

echo "[start] output=$OUT_DIR effective_local_batch=8 frame_stride=3 target_updates=about40000"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

exec "$ROOT/.venv/bin/python" -m accelerate.commands.launch \
  --num_machines 1 \
  --num_processes 1 \
  --num_cpu_threads_per_process 24 \
  --mixed_precision bf16 \
  "$ROOT/scripts/train.py" \
  --config "$RUN_CONFIG" \
  --frame_stride 3

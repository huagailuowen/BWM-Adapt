#!/usr/bin/env bash
#SBATCH --job-name=ls_red_bc
#SBATCH --account=yejin
#SBATCH --partition=yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=24:00:00
#SBATCH --output=logs/lightswitch_redonly_noz_actionbc_bs16_%j.out
#SBATCH --error=logs/lightswitch_redonly_noz_actionbc_bs16_%j.err
#SBATCH --no-requeue

set -euo pipefail

ROOT=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
CONFIG="$ROOT/configs/train/train_lightswitch_fixedclose_nopause_redonly_noz_actionbc_bs16_10k_1gpu.yaml"
CACHE_ROOT="/tmp/$USER/bwm_shared_cache"
MODEL_SOURCE="$ROOT/models/Wan2.2-TI2V-5B"
MODEL_LOCAL="$CACHE_ROOT/Wan2.2-TI2V-5B"
CKPT_SOURCE="$ROOT/ckpt/BLM/step-12000.safetensors"
CKPT_LOCAL="$CACHE_ROOT/BLM/step-12000.safetensors"
RUN_CONFIG="$CACHE_ROOT/configs/lightswitch_redonly_noz_actionbc_bs16_$SLURM_JOB_ID.yaml"

cd "$ROOT"
mkdir -p "$CACHE_ROOT/configs" "$CACHE_ROOT/BLM"

exec 9>"$CACHE_ROOT/.stage_assets.lock"
flock -x 9
if [[ ! -d "$MODEL_LOCAL" ]]; then
    MODEL_TMP="$MODEL_LOCAL.tmp.$SLURM_JOB_ID"
    cp -a "$MODEL_SOURCE" "$MODEL_TMP"
    mv "$MODEL_TMP" "$MODEL_LOCAL"
fi
if [[ ! -s "$CKPT_LOCAL" ]]; then
    CKPT_TMP="$CKPT_LOCAL.tmp.$SLURM_JOB_ID"
    cp "$CKPT_SOURCE" "$CKPT_TMP"
    mv "$CKPT_TMP" "$CKPT_LOCAL"
fi
flock -u 9

sed \
    -e "s|models/Wan2.2-TI2V-5B|$MODEL_LOCAL|g" \
    -e "s|ckpt/BLM/step-12000.safetensors|$CKPT_LOCAL|g" \
    -e "s|__JOB_ID__|$SLURM_JOB_ID|g" \
    "$CONFIG" > "$RUN_CONFIG"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

exec "$ROOT/.venv/bin/python" -m accelerate.commands.launch \
    --num_machines 1 \
    --num_processes 1 \
    --num_cpu_threads_per_process 32 \
    --mixed_precision bf16 \
    "$ROOT/scripts/train.py" \
    --config "$RUN_CONFIG" \
    --frame_stride 3

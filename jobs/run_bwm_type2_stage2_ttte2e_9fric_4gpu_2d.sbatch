#!/usr/bin/env bash
#SBATCH -J bwm-t2-s2-9fric
#SBATCH -A yejin
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=2-00:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

cd ~/TTT-Physics/repos/BWM-Adapt
source ~/TTT-Physics/envs/activate_bwm.sh
mkdir -p logs

CONFIG_PATH="${CONFIG_PATH:-configs/train/train_push_box_9fric_50each_invisible_ttte2e_mild_stage2_10k_4gpu.yaml}"
PORT="${PORT:-29605}"

echo "[job] host=$(hostname)"
echo "[job] start=$(date -Is)"
echo "[job] config=${CONFIG_PATH}"
echo "[job] port=${PORT}"
echo "[job] cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi

accelerate launch \
  --multi_gpu \
  --num_processes 4 \
  --num_cpu_threads_per_process 4 \
  --main_process_port "${PORT}" \
  --mixed_precision bf16 \
  scripts/train_stage2_ttte2e.py \
  --config "${CONFIG_PATH}"

echo "[job] end=$(date -Is)"

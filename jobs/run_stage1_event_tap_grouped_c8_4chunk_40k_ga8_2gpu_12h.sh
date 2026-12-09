#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwmev-gc8-s1
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=260G
#SBATCH --time=12:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

mkdir -p logs/slurm tmp/run_configs outputs

BASE_CONFIG=configs/train/train_push_box_event_tap_segmented80_4chunk_grouped_c8_stage1_40k_ga8.yaml
RUN_CONFIG=tmp/run_configs/train_push_box_event_tap_segmented80_4chunk_grouped_c8_stage1_40k_ga8_2gpu_${SLURM_JOB_ID}.yaml
OUT_DIR=./outputs/push_box_event_tap_segmented80_4chunk_grouped_c8_stage1_40k_ga8_2gpu_${SLURM_JOB_ID}
PORT=$((42000 + SLURM_JOB_ID % 1000))

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  "$RUN_CONFIG"

LOCAL_ROOT=/tmp/${USER}/bwmev_grouped_c8_stage1_${SLURM_JOB_ID}
mkdir -p "$LOCAL_ROOT"
if [ -d ckpt ]; then
  rsync -a ckpt "$LOCAL_ROOT/"
  sed -i "s|ckpt/BLM/step-12000.safetensors|${LOCAL_ROOT}/ckpt/BLM/step-12000.safetensors|" "$RUN_CONFIG"
fi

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

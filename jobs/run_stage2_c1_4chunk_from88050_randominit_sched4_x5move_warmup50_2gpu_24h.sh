#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwm-s2-c1-x5-wu50
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=260G
#SBATCH --time=24:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

mkdir -p logs/slurm tmp/run_configs outputs

BASE_CONFIG=configs/train/train_push_box_6fric_hidden_straight_4chunk_c1_stage2_ttt_from88050_randominit_sched4_x5move_warmup50.yaml
RUN_CONFIG=tmp/run_configs/train_push_box_6fric_hidden_straight_4chunk_c1_stage2_ttt_from88050_randominit_sched4_x5move_warmup50_${SLURM_JOB_ID}.yaml
OUT_DIR=./outputs/push_box_6fric_hidden_straight_4chunk_c1_stage2_ttt_from88050_randominit_sched4_x5move_warmup50_2gpu_${SLURM_JOB_ID}
SOURCE_CKPT=outputs/push_box_6fric_hidden_straight_4chunk_oracle_c1_stage1_40k_ga8_2gpu_88050/step-40200.safetensors
PORT=$((39000 + SLURM_JOB_ID % 1000))

if [ ! -f "$SOURCE_CKPT" ]; then
  echo "Missing source checkpoint: $SOURCE_CKPT" >&2
  exit 2
fi

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  "$RUN_CONFIG"

LOCAL_ROOT=/tmp/${USER}/bwm_stage2_c1_x5_warmup50_${SLURM_JOB_ID}
mkdir -p "$LOCAL_ROOT"
cp "$SOURCE_CKPT" "$LOCAL_ROOT/stage1_step-40200.safetensors"
sed -i "s|${SOURCE_CKPT}|${LOCAL_ROOT}/stage1_step-40200.safetensors|" "$RUN_CONFIG"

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
  scripts/train_stage2_ttt.py --config "$RUN_CONFIG"

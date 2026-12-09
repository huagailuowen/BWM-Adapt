#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwmev-s2-c1-x5
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=260G
#SBATCH --time=24:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: sbatch --dependency=afterok:<stage1_job_id> $0 <stage1_job_id>" >&2
  exit 2
fi

STAGE1_JOB_ID=$1
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

mkdir -p logs/slurm tmp/run_configs outputs

BASE_CONFIG=configs/train/train_push_box_event_tap_segmented80_10action_4chunk_c1_stage2_ttt_x5_warmup50.yaml
RUN_CONFIG=tmp/run_configs/train_push_box_event_tap_segmented80_4chunk_c1_stage2_ttt_x5_warmup50_${SLURM_JOB_ID}.yaml
OUT_DIR=./outputs/push_box_event_tap_segmented80_4chunk_c1_stage2_ttt_x5_warmup50_2gpu_${SLURM_JOB_ID}
STAGE1_OUT=outputs/push_box_event_tap_segmented80_4chunk_oracle_c1_stage1_40k_ga8_2gpu_${STAGE1_JOB_ID}
PORT=$((39000 + SLURM_JOB_ID % 1000))

SOURCE_CKPT=$(find "$STAGE1_OUT" -maxdepth 1 -type f -name 'step-*.safetensors' | sort -V | tail -n 1)
if [ -z "$SOURCE_CKPT" ] || [ ! -f "$SOURCE_CKPT" ]; then
  echo "Missing source checkpoint under: $STAGE1_OUT" >&2
  exit 2
fi

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  "$RUN_CONFIG"

LOCAL_ROOT=/tmp/${USER}/bwmev_stage2_c1_x5_warmup50_${SLURM_JOB_ID}
mkdir -p "$LOCAL_ROOT"
LOCAL_CKPT=${LOCAL_ROOT}/$(basename "$SOURCE_CKPT")
cp "$SOURCE_CKPT" "$LOCAL_CKPT"
sed -i "s|^  ckpt_path: .*|  ckpt_path: \"${LOCAL_CKPT}\"|" "$RUN_CONFIG"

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

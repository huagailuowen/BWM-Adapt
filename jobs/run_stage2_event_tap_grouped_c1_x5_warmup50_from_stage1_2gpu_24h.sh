#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwmev-gc1-s2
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

BASE_CONFIG=configs/train/train_push_box_event_tap_segmented80_4chunk_grouped_c1_stage2_ttt_x5_warmup50.yaml
RUN_CONFIG=tmp/run_configs/train_push_box_event_tap_segmented80_4chunk_grouped_c1_stage2_ttt_x5_warmup50_${SLURM_JOB_ID}.yaml
OUT_DIR=./outputs/push_box_event_tap_segmented80_4chunk_grouped_c1_stage2_ttt_x5_warmup50_2gpu_${SLURM_JOB_ID}
STAGE1_OUT=outputs/push_box_event_tap_segmented80_4chunk_grouped_c1_stage1_40k_ga8_2gpu_${STAGE1_JOB_ID}
PORT=$((43000 + SLURM_JOB_ID % 1000))

SOURCE_CKPT=$(find "$STAGE1_OUT" -maxdepth 1 -type f -name 'step-*.safetensors' | sort -V | tail -n 1)
if [ -z "$SOURCE_CKPT" ] || [ ! -f "$SOURCE_CKPT" ]; then
  echo "Missing source checkpoint under: $STAGE1_OUT" >&2
  exit 2
fi

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  "$RUN_CONFIG"

LOCAL_ROOT=/tmp/${USER}/bwmev_grouped_c1_stage2_${SLURM_JOB_ID}
mkdir -p "$LOCAL_ROOT"
LOCAL_CKPT=${LOCAL_ROOT}/$(basename "$SOURCE_CKPT" .safetensors).filtered.safetensors
SOURCE_CKPT="$SOURCE_CKPT" LOCAL_CKPT="$LOCAL_CKPT" .venv/bin/python - <<'PY'
import os
from safetensors.torch import load_file, save_file
source = os.environ["SOURCE_CKPT"]
target = os.environ["LOCAL_CKPT"]
state = load_file(source, device="cpu")
filtered = {key: value for key, value in state.items() if not key.startswith("friction_context_table.")}
save_file(filtered, target)
print(f"filtered {len(state)} -> {len(filtered)} tensors: {target}", flush=True)
PY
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

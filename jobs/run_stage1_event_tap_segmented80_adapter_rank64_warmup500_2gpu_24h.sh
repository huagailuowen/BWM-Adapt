#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwmev-s1-r64wu
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=24:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

mkdir -p logs/slurm tmp/run_configs outputs

BASE_CONFIG=configs/train/train_push_box_event_tap_segmented80_adapter_rank64_gate007_stage1_40k_ga8_warmup500.yaml
RUN_CONFIG=tmp/run_configs/train_push_box_event_tap_segmented80_adapter_rank64_stage1_warmup500_${SLURM_JOB_ID}.yaml
OUT_DIR=./outputs/push_box_event_tap_segmented80_adapter_rank64_gate007_stage1_40k_ga8_warmup500_2gpu_${SLURM_JOB_ID}
PORT=$((38000 + SLURM_JOB_ID % 1000))

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  "$RUN_CONFIG"

LOCAL_ROOT=/tmp/${USER}/bwmev_stage1_adapter_rank64_warmup500_${SLURM_JOB_ID}
LOCAL_MODEL=${LOCAL_ROOT}/Wan2.2-TI2V-5B
mkdir -p "$LOCAL_ROOT"
rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
sed -i "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"${LOCAL_MODEL}\"|" "$RUN_CONFIG"
if [ -d ckpt ]; then
  rsync -a ckpt "$LOCAL_ROOT/"
  sed -i "s|ckpt/BLM/step-12000.safetensors|${LOCAL_ROOT}/ckpt/BLM/step-12000.safetensors|" "$RUN_CONFIG"
fi

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN

printf '[stage1-r64-warmup500] start wall=%s host=%s job=%s output=%s\n' "$(date '+%F %T %Z')" "$(hostname)" "${SLURM_JOB_ID}" "${OUT_DIR}"
nvidia-smi

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 2 \
  --num_cpu_threads_per_process 8 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train.py --config "$RUN_CONFIG" --find_unused_parameters

printf '[stage1-r64-warmup500] end wall=%s status=0 output=%s\n' "$(date '+%F %T %Z')" "${OUT_DIR}"

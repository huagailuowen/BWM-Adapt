#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwmev-s2-seqsmk
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=420G
#SBATCH --time=08:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

mkdir -p logs/slurm tmp/run_configs outputs

BASE_CONFIG=configs/train/train_push_box_event_tap_segmented80_rank64_sequence_ttte2e_stage2_500step_warmup30.yaml
RUN_CONFIG=tmp/run_configs/train_push_box_event_tap_segmented80_rank64_sequence_ttte2e_lowmem_smoke_${SLURM_JOB_ID}.yaml
SOURCE_CKPT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/outputs/push_box_event_tap_segmented80_adapter_rank64_gate007_stage1_40k_ga8_warmup500_2gpu_88450/step-40000.safetensors
OUT_DIR=./outputs/push_box_event_tap_segmented80_rank64_sequence_ttte2e_lowmem_smoke_1gpu_${SLURM_JOB_ID}

if [ ! -f "$SOURCE_CKPT" ]; then
  echo "[stage2-seq-lowmem-smoke] ERROR: missing source checkpoint: ${SOURCE_CKPT}" >&2
  exit 2
fi

LOCAL_ROOT=/tmp/${USER}/bwmev_stage2_sequence_rank64_lowmem_smoke_${SLURM_JOB_ID}
LOCAL_MODEL=${LOCAL_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT=${LOCAL_ROOT}/stage1_rank64_step40000.safetensors
mkdir -p "$LOCAL_ROOT"
rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
rsync -a "$SOURCE_CKPT" "$LOCAL_CKPT"

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"${LOCAL_MODEL}\"|" \
  -e "s|ckpt_path: \"STAGE1_RANK64_ADAPTER_CKPT_PLACEHOLDER\"|ckpt_path: \"${LOCAL_CKPT}\"|" \
  -e "s|^  stage2_tasks_per_epoch: .*|  stage2_tasks_per_epoch: 30|" \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  -e "s|^  save_steps: .*|  save_steps: 10|" \
  -e "s|^  log_steps: .*|  log_steps: 1|" \
  "$RUN_CONFIG"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

printf '[stage2-seq-lowmem-smoke] start wall=%s host=%s job=%s source=%s output=%s\n' "$(date '+%F %T %Z')" "$(hostname)" "${SLURM_JOB_ID}" "${SOURCE_CKPT}" "${OUT_DIR}"
nvidia-smi

.venv/bin/python -m accelerate.commands.launch \
  --num_processes 1 \
  --num_cpu_threads_per_process 8 \
  --mixed_precision bf16 \
  scripts/train_stage2_ttte2e.py --config "$RUN_CONFIG"

printf '[stage2-seq-lowmem-smoke] end wall=%s status=0 output=%s\n' "$(date '+%F %T %Z')" "${OUT_DIR}"

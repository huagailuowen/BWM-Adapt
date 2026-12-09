#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=bwmev-s2-seqr64
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=360G
#SBATCH --time=24:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

: "${STAGE1_JOB_ID:?Set STAGE1_JOB_ID to the completed stage1 job id.}"

mkdir -p logs/slurm tmp/run_configs outputs

BASE_CONFIG=configs/train/train_push_box_event_tap_segmented80_rank64_sequence_ttte2e_stage2_500step_warmup30.yaml
RUN_CONFIG=tmp/run_configs/train_push_box_event_tap_segmented80_rank64_sequence_ttte2e_stage2_${SLURM_JOB_ID}.yaml
STAGE1_OUT_DIR=./outputs/push_box_event_tap_segmented80_adapter_rank64_gate007_stage1_40k_ga8_warmup500_2gpu_${STAGE1_JOB_ID}
SOURCE_CKPT=$(ls -t "${STAGE1_OUT_DIR}"/*.safetensors | head -1)
OUT_DIR=./outputs/push_box_event_tap_segmented80_rank64_sequence_ttte2e_stage2_500step_warmup30_2gpu_${SLURM_JOB_ID}
PORT=$((39000 + SLURM_JOB_ID % 1000))

if [ -z "${SOURCE_CKPT}" ] || [ ! -f "${SOURCE_CKPT}" ]; then
  echo "[stage2-seq-r64] ERROR: no stage1 checkpoint found in ${STAGE1_OUT_DIR}" >&2
  exit 2
fi

LOCAL_ROOT=/tmp/${USER}/bwmev_stage2_sequence_rank64_${SLURM_JOB_ID}
LOCAL_MODEL=${LOCAL_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT=${LOCAL_ROOT}/stage1_rank64.safetensors
mkdir -p "$LOCAL_ROOT"
rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
rsync -a "$SOURCE_CKPT" "$LOCAL_CKPT"

cp "$BASE_CONFIG" "$RUN_CONFIG"
sed -i \
  -e "s|model_paths: \"models/Wan2.2-TI2V-5B\"|model_paths: \"${LOCAL_MODEL}\"|" \
  -e "s|ckpt_path: \"STAGE1_RANK64_ADAPTER_CKPT_PLACEHOLDER\"|ckpt_path: \"${LOCAL_CKPT}\"|" \
  -e "s|^  output_path: .*|  output_path: \"${OUT_DIR}\"|" \
  "$RUN_CONFIG"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN

printf '[stage2-seq-r64] start wall=%s host=%s job=%s stage1_job=%s source=%s output=%s\n' "$(date '+%F %T %Z')" "$(hostname)" "${SLURM_JOB_ID}" "${STAGE1_JOB_ID}" "${SOURCE_CKPT}" "${OUT_DIR}"
nvidia-smi

.venv/bin/python -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 2 \
  --num_cpu_threads_per_process 8 \
  --main_process_port "$PORT" \
  --mixed_precision bf16 \
  scripts/train_stage2_ttte2e.py --config "$RUN_CONFIG"

printf '[stage2-seq-r64] end wall=%s status=0 output=%s\n' "$(date '+%F %T %Z')" "${OUT_DIR}"

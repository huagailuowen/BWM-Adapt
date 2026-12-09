#!/usr/bin/env bash
#SBATCH -J bwm-s2-6f
#SBATCH -A yejin
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=2-00:00:00
#SBATCH --no-requeue
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt

export PYTHONUNBUFFERED=1
export HF_HOME=/hai/scratch/cyzhou05/hf_cache
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

VENV="/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/.venv"
if [ -z "${STAGE1_WARMUP_JOB_ID:-}" ]; then
  echo '[stage2-6fric] ERROR: STAGE1_WARMUP_JOB_ID is required' >&2
  exit 2
fi
SOURCE_DIR="outputs/push_box_6fric_hidden_straight_stage1_adapter_warmup_all_layers_gate007_4000_${STAGE1_WARMUP_JOB_ID}"
SOURCE_CKPT="$(find "${SOURCE_DIR}" -maxdepth 1 -type f -name '*.safetensors' -printf '%T@ %p\n' | sort -n | tail -n 1 | cut -d' ' -f2-)"
if [ -z "${SOURCE_CKPT}" ]; then
  echo "[stage2-6fric] ERROR: no source checkpoint found in ${SOURCE_DIR}" >&2
  exit 2
fi

LOCAL_ROOT="/tmp/${USER}/bwm_stage2_6fric_${SLURM_JOB_ID}"
LOCAL_MODEL="${LOCAL_ROOT}/Wan2.2-TI2V-5B"
LOCAL_CKPT="${LOCAL_ROOT}/stage1_adapter_warmup.safetensors"
BASE_CONFIG="configs/train/train_push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_ttte2e_mild_stage2_10k_4gpu.yaml"
RUN_CONFIG="/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/tmp/run_configs/stage2_6fric_ttte2e_${SLURM_JOB_ID}.yaml"
OUTPUT_PATH="./outputs/push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_ttte2e_mild_stage2_10k_4gpu_${SLURM_JOB_ID}"

printf '[stage2-6fric] start wall=%s host=%s job=%s source_ckpt=%s output=%s\n' "$(date '+%F %T %Z')" "$(hostname)" "${SLURM_JOB_ID}" "${SOURCE_CKPT}" "${OUTPUT_PATH}"
nvidia-smi
mkdir -p "${LOCAL_ROOT}" "$(dirname "${RUN_CONFIG}")"
rsync -a models/Wan2.2-TI2V-5B/ "${LOCAL_MODEL}/"
rsync -a "${SOURCE_CKPT}" "${LOCAL_CKPT}"
cp "${BASE_CONFIG}" "${RUN_CONFIG}"
"${VENV}/bin/python" - <<PY
from pathlib import Path
path = Path('${RUN_CONFIG}')
text = path.read_text()
text = text.replace('model_paths: "models/Wan2.2-TI2V-5B"', 'model_paths: "${LOCAL_MODEL}"')
text = text.replace('ckpt_path: "STAGE1_ADAPTER_WARMUP_FINAL_CKPT_PLACEHOLDER"', 'ckpt_path: "${LOCAL_CKPT}"')
text = text.replace('output_path: "./outputs/push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_ttte2e_mild_stage2_10k_4gpu_PENDING_JOB"', 'output_path: "${OUTPUT_PATH}"')
path.write_text(text)
print('[stage2-6fric] run_config=' + str(path))
PY
"${VENV}/bin/python" -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 4 \
  --mixed_precision bf16 \
  scripts/train_stage2_ttte2e.py --config "${RUN_CONFIG}"
printf '[stage2-6fric] end wall=%s status=0\n' "$(date '+%F %T %Z')"

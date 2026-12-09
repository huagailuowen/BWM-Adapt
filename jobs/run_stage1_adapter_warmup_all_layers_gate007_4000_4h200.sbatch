#!/usr/bin/env bash
#SBATCH -J bwm-s1-adapt007
#SBATCH -A yejin
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=16:00:00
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
SOURCE_CKPT="/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/outputs/push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_no_c_stage1_ttte2e_ga4_continue_10k_4gpu_87729/step-10200.safetensors"
BASE_CONFIG="configs/train/train_push_box_6fric_hidden_straight_stage1_adapter_warmup_all_layers_gate007_4000.yaml"
RUN_CONFIG="tmp/run_configs/stage1_adapter_warmup_all_layers_gate007_4000_${SLURM_JOB_ID}.yaml"
OUTPUT_PATH="./outputs/push_box_6fric_hidden_straight_stage1_adapter_warmup_all_layers_gate007_4000_${SLURM_JOB_ID}"
LOCAL_ROOT="/tmp/${USER}/bwm_stage1_adapter_warmup_${SLURM_JOB_ID}"
LOCAL_MODEL="${LOCAL_ROOT}/Wan2.2-TI2V-5B"
LOCAL_CKPT="${LOCAL_ROOT}/stage1_ga4.safetensors"

printf '[stage1-adapter-warmup] start wall=%s host=%s job=%s source_ckpt=%s output=%s\n' "$(date '+%F %T %Z')" "$(hostname)" "${SLURM_JOB_ID}" "${SOURCE_CKPT}" "${OUTPUT_PATH}"
nvidia-smi

if [ ! -f "${SOURCE_CKPT}" ]; then
  echo "[stage1-adapter-warmup] ERROR: missing source checkpoint: ${SOURCE_CKPT}" >&2
  exit 2
fi

mkdir -p "${LOCAL_ROOT}" "$(dirname "${RUN_CONFIG}")"
rsync -a models/Wan2.2-TI2V-5B/ "${LOCAL_MODEL}/"
rsync -a "${SOURCE_CKPT}" "${LOCAL_CKPT}"
cp "${BASE_CONFIG}" "${RUN_CONFIG}"
"${VENV}/bin/python" - <<PY
from pathlib import Path
path = Path('${RUN_CONFIG}')
text = path.read_text()
text = text.replace('model_paths: "models/Wan2.2-TI2V-5B"', 'model_paths: "${LOCAL_MODEL}"')
text = text.replace('ckpt_path: "STAGE1_GA4_FINAL_CKPT_PLACEHOLDER"', 'ckpt_path: "${LOCAL_CKPT}"')
text = text.replace('output_path: "./outputs/push_box_6fric_hidden_straight_stage1_adapter_warmup_all_layers_gate007_4000_PENDING_JOB"', 'output_path: "${OUTPUT_PATH}"')
path.write_text(text)
print('[stage1-adapter-warmup] run_config=' + str(path), flush=True)
PY

"${VENV}/bin/python" -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 4 \
  --num_cpu_threads_per_process 8 \
  --main_process_port "$((27000 + SLURM_JOB_ID % 1000))" \
  --mixed_precision bf16 \
  scripts/train.py --config "${RUN_CONFIG}"

printf '[stage1-adapter-warmup] end wall=%s status=0 output=%s\n' "$(date '+%F %T %Z')" "${OUTPUT_PATH}"

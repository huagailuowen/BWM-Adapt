#!/usr/bin/env bash
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt

export PYTHONUNBUFFERED=1
export HF_HOME=/hai/scratch/cyzhou05/hf_cache
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=16

VENV="/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/.venv"
BASE_CONFIG="configs/train/train_push_box_6fric_hidden_straight_8chunk_oracle_c1_stage1.yaml"
SOURCE_CKPT="/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/ckpt/BLM/step-12000.safetensors"
JOB_ID="${SLURM_JOB_ID:-local}"
LOCAL_ROOT="/tmp/${USER}/bwm_stage1_oracle_c1_8chunk_trial_${JOB_ID}"
LOCAL_MODEL="${LOCAL_ROOT}/Wan2.2-TI2V-5B"
LOCAL_CKPT="${LOCAL_ROOT}/blm_step12000.safetensors"
RUN_CONFIG="tmp/run_configs/stage1_oracle_c1_8chunk_trial_${JOB_ID}.yaml"
OUTPUT_PATH="./outputs/push_box_6fric_hidden_straight_8chunk_oracle_c1_stage1_trial_1gpu_${JOB_ID}"

printf '[stage1-oracle-c1-8chunk-trial] start wall=%s host=%s job=%s source_ckpt=%s output=%s\n' "$(date '+%F %T %Z')" "$(hostname)" "${JOB_ID}" "${SOURCE_CKPT}" "${OUTPUT_PATH}"
nvidia-smi
if [ ! -f "${SOURCE_CKPT}" ]; then
  echo "[stage1-oracle-c1-8chunk-trial] ERROR: missing source checkpoint: ${SOURCE_CKPT}" >&2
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
replacements = {
    'model_paths: "models/Wan2.2-TI2V-5B"': 'model_paths: "${LOCAL_MODEL}"',
    'dataset_repeat: 17': 'dataset_repeat: 1',
    'checkpoint_save_minutes: 20': 'checkpoint_save_minutes: 60',
    'save_steps: null': 'save_steps: 300',
    'log_steps: 10': 'log_steps: 2',
    'ckpt_path: "ckpt/BLM/step-12000.safetensors"': 'ckpt_path: "${LOCAL_CKPT}"',
    'output_path: "./outputs/push_box_6fric_hidden_straight_8chunk_oracle_c1_stage1_PENDING_JOB"': 'output_path: "${OUTPUT_PATH}"',
}
for src, dst in replacements.items():
    if src not in text:
        raise RuntimeError(f'missing replacement anchor: {src}')
    text = text.replace(src, dst)
path.write_text(text)
print('[stage1-oracle-c1-8chunk-trial] run_config=' + str(path), flush=True)
PY
"${VENV}/bin/python" -m accelerate.commands.launch \
  --num_machines 1 \
  --num_processes 1 \
  --num_cpu_threads_per_process 16 \
  --main_process_port "$((35000 + SLURM_JOB_ID % 1000))" \
  --mixed_precision bf16 \
  scripts/train.py --config "${RUN_CONFIG}"
printf '[stage1-oracle-c1-8chunk-trial] end wall=%s status=0 output=%s\n' "$(date '+%F %T %Z')" "${OUTPUT_PATH}"

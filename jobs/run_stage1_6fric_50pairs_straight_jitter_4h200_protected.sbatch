#!/usr/bin/env bash
#SBATCH -J bwm-s1-6f-p
#SBATCH -A yejin
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=1-00:00:00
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
LOCAL_ROOT="/tmp/${USER}/bwm_stage1_6fric_protected_${SLURM_JOB_ID}"
LOCAL_MODEL="${LOCAL_ROOT}/Wan2.2-TI2V-5B"
LOCAL_CKPT="${LOCAL_ROOT}/resume.safetensors"
BASE_CONFIG="configs/train/train_push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_no_c_stage1_ttte2e_10k_4gpu_protected.yaml"
RUN_CONFIG="/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/tmp/run_configs/stage1_6fric_protected_${SLURM_JOB_ID}.yaml"
OUTPUT_PATH="./outputs/push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_no_c_stage1_ttte2e_10k_4gpu_protected_${SLURM_JOB_ID}"
SOURCE_CKPT="$("${VENV}/bin/python" - <<'PY'
from pathlib import Path
import re
text = Path('configs/train/train_push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_no_c_stage1_ttte2e_10k_4gpu_protected.yaml').read_text()
print(re.search(r'ckpt_path:\s*"([^"]+)"', text).group(1))
PY
)"

printf '[stage1-6fric-protected] start wall=%s host=%s job=%s source_ckpt=%s output=%s\n' "$(date '+%F %T %Z')" "$(hostname)" "${SLURM_JOB_ID}" "${SOURCE_CKPT}" "${OUTPUT_PATH}"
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
text = text.replace('ckpt_path: "${SOURCE_CKPT}"', 'ckpt_path: "${LOCAL_CKPT}"')
text = text.replace('output_path: "./outputs/push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_no_c_stage1_ttte2e_10k_4gpu_protected_PENDING_JOB"', 'output_path: "${OUTPUT_PATH}"')
path.write_text(text)
print('[stage1-6fric-protected] run_config=' + str(path))
PY
"${VENV}/bin/python" -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 4 \
  --mixed_precision bf16 \
  scripts/train.py --config "${RUN_CONFIG}"
printf '[stage1-6fric-protected] end wall=%s status=0\n' "$(date '+%F %T %Z')"

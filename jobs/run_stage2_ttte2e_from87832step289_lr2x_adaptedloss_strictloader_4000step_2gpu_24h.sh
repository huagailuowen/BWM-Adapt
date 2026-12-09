#!/usr/bin/env bash
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt

export PYTHONUNBUFFERED=1
export HF_HOME=/hai/scratch/cyzhou05/hf_cache
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

VENV="/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/.venv"
BASE_CONFIG="configs/train/train_push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_ttte2e_mild_stage2_10k_4gpu.yaml"
SOURCE_CKPT="/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/outputs/push_box_6fric_stage2_warmup_lasthalf_sched06_03_01_003_hybrid_q1_s02_imp5_500step_2gpu_87832/step-289.safetensors"
JOB_ID="${SLURM_JOB_ID:-local}"
LOCAL_ROOT="/tmp/${USER}/bwm_stage2_from87832s289_lr2x_adapted_strict_4000_${JOB_ID}"
LOCAL_MODEL="${LOCAL_ROOT}/Wan2.2-TI2V-5B"
LOCAL_CKPT="${LOCAL_ROOT}/stage2_hybrid_87832_step289.safetensors"
RUN_CONFIG="tmp/run_configs/stage2_from87832step289_lr2x_adaptedloss_strictloader_4000step_${JOB_ID}.yaml"
OUTPUT_PATH="./outputs/push_box_6fric_stage2_from87832step289_lr2x_adaptedloss_strictloader_4000step_2gpu_${JOB_ID}"

printf '[stage2-from87832s289-lr2x-adaptedloss-strictloader-4000] start wall=%s host=%s job=%s source_ckpt=%s output=%s\n' "$(date '+%F %T %Z')" "$(hostname)" "${JOB_ID}" "${SOURCE_CKPT}" "${OUTPUT_PATH}"
nvidia-smi
if [ ! -f "${SOURCE_CKPT}" ]; then
  echo "[stage2-from87832s289-lr2x-adaptedloss-strictloader-4000] ERROR: missing source checkpoint: ${SOURCE_CKPT}" >&2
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
    'stage2_tasks_per_epoch: 40000': 'stage2_tasks_per_epoch: 1000',
    'stage2_show_eval_weight: 0.1': 'stage2_show_eval_weight: 0.2',
    'stage2_gap_weight: 0.2': 'stage2_gap_weight: 0.0',
    'stage2_inner_steps: 10': 'stage2_inner_steps: 20',
    'ttte2e_inner_lr: 0.02': 'ttte2e_inner_lr: 0.60\\n  ttte2e_inner_lr_schedule: "5@0.60,5@0.30,5@0.10,5@0.03"',
    'ttte2e_outer_dit_layers: "last_half"': 'ttte2e_outer_dit_layers: "last_half"\\n  ttte2e_outer_objective: "adapted_loss"\\n  ttte2e_relative_improve_weight: 0.0',
    'learning_rate: 1e-5': 'learning_rate: 2e-5',
    'num_epochs: 1': 'num_epochs: 8',
    'checkpoint_save_minutes: 20': 'checkpoint_save_minutes: 120',
    'log_steps: 10': 'log_steps: 2',
    'ckpt_path: "STAGE1_ADAPTER_WARMUP_FINAL_CKPT_PLACEHOLDER"': 'ckpt_path: "${LOCAL_CKPT}"',
    'output_path: "./outputs/push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_ttte2e_mild_stage2_10k_4gpu_PENDING_JOB"': 'output_path: "${OUTPUT_PATH}"',
}
for src, dst in replacements.items():
    if src not in text:
        raise RuntimeError(f'missing replacement anchor: {src}')
    text = text.replace(src, dst)
path.write_text(text)
print('[stage2-from87832s289-lr2x-adaptedloss-strictloader-4000] run_config=' + str(path), flush=True)
PY
"${VENV}/bin/python" -m accelerate.commands.launch \
  --multi_gpu \
  --num_machines 1 \
  --num_processes 2 \
  --num_cpu_threads_per_process 8 \
  --main_process_port "$((33000 + SLURM_JOB_ID % 1000))" \
  --mixed_precision bf16 \
  scripts/train_stage2_ttte2e.py --config "${RUN_CONFIG}"
printf '[stage2-from87832s289-lr2x-adaptedloss-strictloader-4000] end wall=%s status=0 output=%s\n' "$(date '+%F %T %Z')" "${OUTPUT_PATH}"

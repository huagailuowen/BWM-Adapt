#!/usr/bin/env bash
set -euo pipefail

cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt

export PYTHONUNBUFFERED=1
export HF_HOME=/hai/scratch/cyzhou05/hf_cache
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

VENV="/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/.venv"
BASE_CONFIG="configs/train/train_push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_ttte2e_mild_stage2_10k_4gpu.yaml"
SOURCE_CKPT="/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/outputs/push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_no_c_stage1_ttte2e_ga4_continue_10k_4gpu_87729/step-10200.safetensors"
JOB_ID="${SLURM_JOB_ID:-local}"
LOCAL_ROOT="/tmp/${USER}/bwm_stage2_smallgate_${JOB_ID}"
LOCAL_MODEL="${LOCAL_ROOT}/Wan2.2-TI2V-5B"
LOCAL_CKPT="${LOCAL_ROOT}/stage1_ga4.safetensors"
RUN_CONFIG_DIR="tmp/run_configs/stage2_smallgate_${JOB_ID}"
OUTPUT_ROOT="./outputs/push_box_6fric_stage2_sweep_smallgate_2gpu_${JOB_ID}"
LOG_ROOT="logs/stage2_sweep_smallgate_${JOB_ID}"

printf '[smallgate-sweep] start wall=%s host=%s job=%s cuda_visible=%s\n' "$(date '+%F %T %Z')" "$(hostname)" "${JOB_ID}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi
"${VENV}/bin/python" - <<'PY'
import torch
print('[smallgate-sweep] torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), 'count', torch.cuda.device_count(), flush=True)
for i in range(torch.cuda.device_count()):
    print('[smallgate-sweep] gpu', i, torch.cuda.get_device_name(i), flush=True)
PY

if [ ! -f "${SOURCE_CKPT}" ]; then
  echo "[smallgate-sweep] ERROR: missing source checkpoint: ${SOURCE_CKPT}" >&2
  exit 2
fi

mkdir -p "${LOCAL_ROOT}" "${RUN_CONFIG_DIR}" "${OUTPUT_ROOT}" "${LOG_ROOT}"
if [ ! -d "${LOCAL_MODEL}" ]; then
  rsync -a models/Wan2.2-TI2V-5B/ "${LOCAL_MODEL}/"
fi
if [ ! -f "${LOCAL_CKPT}" ]; then
  rsync -a "${SOURCE_CKPT}" "${LOCAL_CKPT}"
fi

"${VENV}/bin/python" - <<PY
from pathlib import Path
base = Path('${BASE_CONFIG}').read_text()
run_dir = Path('${RUN_CONFIG_DIR}')
output_root = '${OUTPUT_ROOT}'
local_model = '${LOCAL_MODEL}'
local_ckpt = '${LOCAL_CKPT}'
variants = [
    dict(name='gate000_lr05_steps20_clip1', gate='0.0', inner_lr='0.05', inner_clip='1.0', inner_steps='20', inner_reg='0.0', outer_reg='0.0', outer_lr='1e-5', tasks='80'),
    dict(name='gate005_lr02_steps10_clip1', gate='0.005', inner_lr='0.02', inner_clip='1.0', inner_steps='10', inner_reg='0.0', outer_reg='0.0', outer_lr='1e-5', tasks='80'),
    dict(name='gate010_lr02_steps10_clip1', gate='0.01', inner_lr='0.02', inner_clip='1.0', inner_steps='10', inner_reg='0.0', outer_reg='0.0', outer_lr='1e-5', tasks='80'),
    dict(name='gate010_lr05_steps10_clip1', gate='0.01', inner_lr='0.05', inner_clip='1.0', inner_steps='10', inner_reg='0.0', outer_reg='0.0', outer_lr='1e-5', tasks='80'),
    dict(name='gate020_lr02_steps20_clip1', gate='0.02', inner_lr='0.02', inner_clip='1.0', inner_steps='20', inner_reg='0.0', outer_reg='0.0', outer_lr='1e-5', tasks='80'),
]
for item in variants:
    text = base
    replacements = {
        'model_paths: "models/Wan2.2-TI2V-5B"': f'model_paths: "{local_model}"',
        'physical_adapter_gate_init: 0.0': f'physical_adapter_gate_init: {item["gate"]}',
        'stage2_tasks_per_epoch: 40000': f'stage2_tasks_per_epoch: {item["tasks"]}',
        'stage2_inner_steps: 5': f'stage2_inner_steps: {item["inner_steps"]}',
        'ttte2e_inner_lr: 0.001': f'ttte2e_inner_lr: {item["inner_lr"]}',
        'ttte2e_inner_grad_clip: 0.1': f'ttte2e_inner_grad_clip: {item["inner_clip"]}',
        'ttte2e_inner_reg_weight: 0.0001': f'ttte2e_inner_reg_weight: {item["inner_reg"]}',
        'ttte2e_outer_reg_weight: 0.0001': f'ttte2e_outer_reg_weight: {item["outer_reg"]}',
        'learning_rate: 1e-5': f'learning_rate: {item["outer_lr"]}',
        'checkpoint_save_minutes: 20': 'checkpoint_save_minutes: 120',
        'log_steps: 10': 'log_steps: 1',
        'ckpt_path: "STAGE1_GA4_FINAL_CKPT_PLACEHOLDER"': f'ckpt_path: "{local_ckpt}"',
        'output_path: "./outputs/push_box_6fric_50pairs_straight_jitter_35_35_hidden_straight_ttte2e_mild_stage2_10k_4gpu_PENDING_JOB"': f'output_path: "{output_root}/{item["name"]}"',
    }
    for src, dst in replacements.items():
        if src not in text:
            raise RuntimeError(f'missing replacement anchor: {src}')
        text = text.replace(src, dst)
    path = run_dir / f'{item["name"]}.yaml'
    path.write_text(text)
    print(f'[smallgate-sweep] config {item["name"]}: {path}', flush=True)
PY

BASE_PORT=$((28000 + (${SLURM_JOB_ID:-1000} % 1000)))
idx=0
for cfg in "${RUN_CONFIG_DIR}"/*.yaml; do
  name="$(basename "${cfg}" .yaml)"
  port=$((BASE_PORT + idx))
  log_file="${LOG_ROOT}/${name}.log"
  printf '[smallgate-sweep] variant_start wall=%s name=%s port=%s cfg=%s log=%s\n' "$(date '+%F %T %Z')" "${name}" "${port}" "${cfg}" "${log_file}"
  set +e
  "${VENV}/bin/python" -m accelerate.commands.launch \
    --multi_gpu \
    --num_machines 1 \
    --num_processes 2 \
    --num_cpu_threads_per_process 8 \
    --main_process_port "${port}" \
    --mixed_precision bf16 \
    scripts/train_stage2_ttte2e.py --config "${cfg}" 2>&1 | tee "${log_file}"
  status=${PIPESTATUS[0]}
  set -e
  printf '[smallgate-sweep] variant_end wall=%s name=%s status=%s\n' "$(date '+%F %T %Z')" "${name}" "${status}"
  if [ "${status}" -ne 0 ]; then
    echo "[smallgate-sweep] stopping after failed variant ${name}" >&2
    exit "${status}"
  fi
  idx=$((idx + 1))
done

printf '[smallgate-sweep] end wall=%s status=0 output_root=%s log_root=%s\n' "$(date '+%F %T %Z')" "${OUTPUT_ROOT}" "${LOG_ROOT}"

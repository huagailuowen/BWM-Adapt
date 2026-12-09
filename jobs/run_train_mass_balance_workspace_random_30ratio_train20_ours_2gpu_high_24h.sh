#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin
#SBATCH --qos=yejin
#SBATCH --job-name=mb-rnd30-ours-c32
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail
ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"
TEMPLATE=configs/train/train_mass_balance_workspace_random_30ratio_train20_mainview_4env8chunk_stride2_curriculum_c32_old_random_stage1_4300.yaml
RUN_CONFIG="tmp/run_configs/mass_balance_random30_ours_${SLURM_JOB_ID}.yaml"
CACHE="/tmp/${USER}/bwm_shared"
WAN="$CACHE/Wan2.2-TI2V-5B"
BLM="$CACHE/BLM-step-12000.safetensors"
mkdir -p "$CACHE" tmp/run_configs logs/methods

(
  flock 9
  complete=true
  for file in diffusion_pytorch_model.safetensors.index.json \
    diffusion_pytorch_model-00001-of-00003.safetensors \
    diffusion_pytorch_model-00002-of-00003.safetensors \
    diffusion_pytorch_model-00003-of-00003.safetensors Wan2.2_VAE.pth; do
    if [[ ! -s "$WAN/$file" ]]; then complete=false; fi
  done
  if [[ "$complete" != true ]]; then
    mkdir -p "$WAN"
    rsync -aL --partial models/Wan2.2-TI2V-5B/ "$WAN/"
  else
    printf '[cache] reusing %s\n' "$WAN"
  fi
  if [[ ! -s "$BLM" ]] || [[ "$(stat -c %s "$BLM")" != "$(stat -Lc %s ckpt/BLM/step-12000.safetensors)" ]]; then
    rsync -aL --partial ckpt/BLM/step-12000.safetensors "$BLM.partial"
    mv "$BLM.partial" "$BLM"
  fi
) 9>"$CACHE/staging.lock"

.venv/bin/python - "$TEMPLATE" "$RUN_CONFIG" "$WAN" "$BLM" <<'PY'
import os
from pathlib import Path
import sys
import yaml

template, destination, wan, blm = sys.argv[1:]
config = yaml.safe_load(Path(template).read_text())
config['model']['model_paths'] = wan
config['output']['ckpt_path'] = blm
config['output']['output_path'] = config['output']['output_path'].replace('PENDING_JOB', os.environ['SLURM_JOB_ID'])
output = Path(config['output']['output_path'])
output.mkdir(parents=True, exist_ok=False)
payload = yaml.safe_dump(config, sort_keys=False)
Path(destination).write_text(payload)
(output / 'launch_config.yaml').write_text(payload)
print(f'[launch] config={destination} output={output}', flush=True)
print('[launch] ours C32; original 20 train ratios; main view only; stride=2; 41 frames; batch=2x4x8=64; max_updates=4300', flush=True)
PY

PORT=$(.venv/bin/python - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(('', 0))
    print(sock.getsockname()[1])
PY
)
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export OMP_NUM_THREADS=8 NCCL_DEBUG=WARN MALLOC_ARENA_MAX=2
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
nvidia-smi -L
exec .venv/bin/python -m accelerate.commands.launch \
  --multi_gpu --num_machines 1 --num_processes 2 \
  --num_cpu_threads_per_process 8 --main_process_port "$PORT" \
  --mixed_precision bf16 scripts/train_stage1_grouped_context.py \
  --config "$RUN_CONFIG" --find_unused_parameters

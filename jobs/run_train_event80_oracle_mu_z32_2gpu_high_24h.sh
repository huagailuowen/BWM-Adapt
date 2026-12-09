#!/usr/bin/env bash
#SBATCH --job-name=ev80-oracle32
#SBATCH --partition=yejin
#SBATCH --account=yejin
#SBATCH --qos=yejin
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=24:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
MODE=${1:-train}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 NCCL_DEBUG=WARN
export BWM_ORACLE_DEADLINE=$(( $(date +%s) + 23 * 3600 ))
CACHE_ROOT=/tmp/$USER/bwm_shared
WAN_LOCAL=$CACHE_ROOT/Wan2.2-TI2V-5B
BLM_LOCAL=$CACHE_ROOT/BLM-step-12000.safetensors
BLM_SOURCE=$REPO/ckpt/BLM/step-12000.safetensors
RUN_CONFIG=tmp/run_configs/event80_oracle_mu_z32_${MODE}_${SLURM_JOB_ID}.yaml
mkdir -p "$CACHE_ROOT" tmp/run_configs logs/methods
nvidia-smi -L
df -h /tmp
(
  flock 9
  complete=true
  for file in diffusion_pytorch_model.safetensors.index.json diffusion_pytorch_model-00001-of-00003.safetensors diffusion_pytorch_model-00002-of-00003.safetensors diffusion_pytorch_model-00003-of-00003.safetensors Wan2.2_VAE.pth; do
    if [[ ! -s "$WAN_LOCAL/$file" ]]; then complete=false; fi
  done
  if [[ "$complete" != true ]]; then
    mkdir -p "$WAN_LOCAL"
    rsync -aL --partial models/Wan2.2-TI2V-5B/ "$WAN_LOCAL/"
  fi
  if [[ ! -s "$BLM_LOCAL" ]] || [[ $(stat -c %s "$BLM_LOCAL") != $(stat -Lc %s "$BLM_SOURCE") ]]; then
    rsync -aL --partial "$BLM_SOURCE" "${BLM_LOCAL}.partial"
    mv "${BLM_LOCAL}.partial" "$BLM_LOCAL"
  fi
) 9>"$CACHE_ROOT/staging.lock"
python - "$RUN_CONFIG" "$WAN_LOCAL" "$BLM_LOCAL" "$MODE" "$SLURM_JOB_ID" <<'PY'
from pathlib import Path
import sys
import yaml
destination, wan, blm, mode, job_id = sys.argv[1:]
config = yaml.safe_load(Path("configs/train/train_push_box_event80_oracle_mu_z32_2gpu_24h.yaml").read_text())
config["model"]["model_paths"] = wan
config["output"]["ckpt_path"] = blm
output = Path(f"outputs/method_benchmarks/pushbox_friction_event80/oracle_mu_z32_{mode}_job_{job_id}/checkpoints")
output.mkdir(parents=True, exist_ok=False)
config["output"]["output_path"] = str(output)
text = yaml.safe_dump(config, sort_keys=False)
Path(destination).write_text(text)
(output.parent / "launch_config.yaml").write_text(text)
print(f"[launch] mode={mode} config={destination} output={output}", flush=True)
PY
python scripts/train_event80_oracle_friction.py --config "$RUN_CONFIG" --preflight_only
PORT=$(python - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("", 0))
    print(sock.getsockname()[1])
PY
)
EXTRA=()
if [[ "$MODE" == smoke ]]; then EXTRA+=(--smoke_test); fi
exec python -m accelerate.commands.launch --multi_gpu --num_machines 1 --num_processes 2 \
  --num_cpu_threads_per_process 8 --main_process_port "$PORT" --mixed_precision bf16 \
  scripts/train_event80_oracle_friction.py --config "$RUN_CONFIG" "${EXTRA[@]}"

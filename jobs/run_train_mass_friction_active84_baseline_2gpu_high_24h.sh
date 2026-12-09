#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH -p yejin
#SBATCH --qos=yejin
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=1-00:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail
ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"
OUTPUT_ID=${RUN_OUTPUT_ID:-$SLURM_JOB_ID}
TTT_START_STEP=${TTT_START_STEP:-0}
TTT_RESUME_CKPT=${TTT_RESUME_CKPT:-}
case "${1:-}" in
  dino)
    CONFIG=configs/train/train_mass_friction100_active84_dinov2_concat_mlp_random_k1k2_total6_4envpergpu_2gpu_24h.yaml
    RUNNER=scripts/methods/train_dinov2_event80.py
    ;;
  ttt|ttt_detach3)
    CONFIG=configs/train/train_mass_friction100_active84_ttt_kqv_prequential6_4envpergpu_2gpu_24h.yaml
    if [[ "$1" == ttt_detach3 ]]; then
      CONFIG=configs/train/train_mass_friction100_active84_ttt_kqv_prequential6_detach3_4envpergpu_2gpu_24h.yaml
    fi
    RUNNER=scripts/methods/train_ttt_kvb_event80.py
    ;;
  *) printf 'usage: %s dino|ttt|ttt_detach3\n' "$0" >&2; exit 2 ;;
esac

CACHE=/tmp/$USER/bwm_shared
WAN=$CACHE/Wan2.2-TI2V-5B
DINO=$CACHE/dinov2-base
BLM=$CACHE/BLM-step-12000.safetensors
MODEL_CKPT=$BLM
if [[ -n "$TTT_RESUME_CKPT" ]]; then
  RESUME_SOURCE=$(readlink -f "$TTT_RESUME_CKPT")
  [[ -s "$RESUME_SOURCE" ]] || { echo "missing resume checkpoint: $TTT_RESUME_CKPT" >&2; exit 1; }
  RESUME_TAG=${TTT_RESUME_TAG:-$(basename "$RESUME_SOURCE" .safetensors)}
  MODEL_CKPT=$CACHE/resume_checkpoints/mass-friction-${RESUME_TAG}.safetensors
fi
RUN_CONFIG=tmp/run_configs/mass_friction84_${1}_${SLURM_JOB_ID}.yaml
mkdir -p "$CACHE" tmp/run_configs logs/methods

# Match the modern cache/lock used by the other current baseline jobs.
# rsync preserves existing complete files instead of making per-job copies.
(
  flock 9
  if [[ ! -s "$WAN/diffusion_pytorch_model-00003-of-00003.safetensors" || ! -s "$WAN/Wan2.2_VAE.pth" ]]; then
    mkdir -p "$WAN"
    rsync -aL --partial models/Wan2.2-TI2V-5B/ "$WAN/"
  fi
  if [[ ! -s "$BLM" ]] || [[ "$(stat -c %s "$BLM")" != "$(stat -Lc %s ckpt/BLM/step-12000.safetensors)" ]]; then
    rsync -aL --partial ckpt/BLM/step-12000.safetensors "$BLM.partial"
    mv "$BLM.partial" "$BLM"
  fi
  if [[ -n "$TTT_RESUME_CKPT" ]] && { [[ ! -s "$MODEL_CKPT" ]] || [[ "$(stat -c %s "$MODEL_CKPT" 2>/dev/null || echo 0)" != "$(stat -Lc %s "$RESUME_SOURCE")" ]]; }; then
    mkdir -p "$(dirname "$MODEL_CKPT")"
    rsync -aL --partial "$RESUME_SOURCE" "$MODEL_CKPT.partial"
    mv "$MODEL_CKPT.partial" "$MODEL_CKPT"
  fi
  if [[ "$1" == dino ]]; then
    mkdir -p "$DINO"
    rsync -aL --partial /afs/ir/users/c/y/cyzhou05/TTT-Physics/checkpoints/dinov2-base/ "$DINO/"
  fi
) 9>"$CACHE/staging.lock"

sed \
  -e "s|models/Wan2.2-TI2V-5B|$WAN|" \
  -e "s|ckpt/BLM/step-12000.safetensors|$MODEL_CKPT|" \
  -e "s|/afs/ir/users/c/y/cyzhou05/TTT-Physics/checkpoints/dinov2-base|$DINO|" \
  -e "s|seed_20260719/checkpoints|seed_20260719_job_${OUTPUT_ID}/checkpoints|" \
  -e "s|^  ttt_start_step:.*|  ttt_start_step: $TTT_START_STEP|" \
  "$CONFIG" > "$RUN_CONFIG"

PORT=$(.venv/bin/python - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(('', 0))
    print(sock.getsockname()[1])
PY
)
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export OMP_NUM_THREADS=8 NCCL_DEBUG=WARN
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
printf '[launch] method=%s config=%s batch=2x4x6=48 active_envs=84 start_step=%s model_ckpt=%s output_id=%s\n' \
  "$1" "$RUN_CONFIG" "$TTT_START_STEP" "$MODEL_CKPT" "$OUTPUT_ID"
nvidia-smi -L
exec .venv/bin/python -m accelerate.commands.launch \
  --multi_gpu --num_machines 1 --num_processes 2 \
  --num_cpu_threads_per_process 8 --main_process_port "$PORT" \
  --mixed_precision bf16 "$RUNNER" --config "$RUN_CONFIG"

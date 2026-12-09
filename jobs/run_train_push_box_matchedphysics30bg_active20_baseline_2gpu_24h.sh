#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH -p yejin
#SBATCH --qos=yejin
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=1-00:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH -o logs/methods/%x-%j.out
#SBATCH -e logs/methods/%x-%j.err

set -euo pipefail
METHOD=${1:?usage: $0 standard|dino|ttt}
ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"
case "$METHOD" in
  standard)
    CONFIG=configs/train/train_push_box_matchedphysics30bg_active20_standard_pooled_roi10x_2gpu_24h.yaml
    RUNNER=scripts/train.py
    ;;
  dino)
    CONFIG=configs/train/train_push_box_matchedphysics30bg_active20_dinov2_concat_mlp_random_k1k2_roi10x_2gpu_24h.yaml
    RUNNER=scripts/methods/train_dinov2_event80.py
    ;;
  ttt)
    CONFIG=configs/train/train_push_box_matchedphysics30bg_active20_ttt_kqv_prequential6_roi10x_2gpu_24h.yaml
    RUNNER=scripts/methods/train_ttt_kvb_event80.py
    ;;
  *) echo "unknown method: $METHOD" >&2; exit 2 ;;
esac

CACHE=/tmp/$USER/bwm_shared
WAN=$CACHE/Wan2.2-TI2V-5B
DINO=$CACHE/dinov2-base
BLM=$CACHE/BLM-step-12000.safetensors
RUN_CONFIG=tmp/run_configs/pb30a20_${METHOD}_${SLURM_JOB_ID}.yaml
mkdir -p "$CACHE" tmp/run_configs logs/methods
(
  flock 9
  if [[ ! -s "$WAN/diffusion_pytorch_model-00003-of-00003.safetensors" || ! -s "$WAN/Wan2.2_VAE.pth" ]]; then
    mkdir -p "$WAN"
    rsync -aL --partial models/Wan2.2-TI2V-5B/ "$WAN/"
  fi
  if [[ ! -s "$BLM" ]]; then
    rsync -aL --partial ckpt/BLM/step-12000.safetensors "$BLM.partial"
    mv "$BLM.partial" "$BLM"
  fi
  if [[ "$METHOD" == dino && ! -s "$DINO/config.json" ]]; then
    mkdir -p "$DINO"
    rsync -aL --partial /afs/ir/users/c/y/cyzhou05/TTT-Physics/checkpoints/dinov2-base/ "$DINO/"
  fi
) 9>"$CACHE/staging.lock"

sed \
  -e "s|models/Wan2.2-TI2V-5B|$WAN|" \
  -e "s|ckpt/BLM/step-12000.safetensors|$BLM|" \
  -e "s|/afs/ir/users/c/y/cyzhou05/TTT-Physics/checkpoints/dinov2-base|$DINO|" \
  -e "s|__JOB_ID__|$SLURM_JOB_ID|" \
  "$CONFIG" > "$RUN_CONFIG"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 NCCL_DEBUG=WARN MALLOC_ARENA_MAX=2
PORT=$((20000 + SLURM_JOB_ID % 20000))
exec "$ROOT/.venv/bin/python" -m accelerate.commands.launch \
  --multi_gpu --num_machines 1 --num_processes 2 \
  --num_cpu_threads_per_process 8 --main_process_port "$PORT" --mixed_precision bf16 \
  "$RUNNER" --config "$RUN_CONFIG"

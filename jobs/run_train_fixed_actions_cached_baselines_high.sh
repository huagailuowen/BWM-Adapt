#!/usr/bin/env bash
#SBATCH --job-name=fixed-baseline7300
#SBATCH --account=yejin
#SBATCH --partition=yejin
#SBATCH --qos=yejin
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --constraint="141G|180G"
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=1-00:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail
REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export PYTHONPATH="$REPO:$REPO/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled PYTHONUNBUFFERED=1
METHOD=${1:?standard or dino required}
OUT=${2:?independent output directory required}
RECIPE=${3:-configs/train/train_fixed_actions_main120_standard_dino_7300.yaml}
if [[ -f "$OUT/.training_complete" ]]; then exit 0; fi
python scripts/methods/train_fixed_actions_cached_baselines.py prepare --method "$METHOD" --output-dir "$OUT" --recipe "$RECIPE"
CACHE=/tmp/$USER/bwm_shared
WAN=$CACHE/Wan2.2-TI2V-5B
BLM=$CACHE/BLM-step-12000.safetensors
DINO=$CACHE/dinov2-base
WAN_SOURCE=$REPO/models/Wan2.2-TI2V-5B
BLM_SOURCE=$REPO/ckpt/BLM/step-12000.safetensors
DINO_SOURCE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/checkpoints/dinov2-base
mkdir -p "$CACHE" "$WAN" "$OUT/launch"
SHARED_WAN=/tmp/$USER/bwm_shared_cache/Wan2.2-TI2V-5B
SHARED_BLM=/tmp/$USER/bwm_shared_cache/ckpt/BLM/step-12000.safetensors
if [[ -s "$SHARED_WAN/Wan2.2_VAE.pth" ]]; then WAN=$SHARED_WAN; fi
if [[ -s "$SHARED_BLM" ]] && [[ $(stat -c %s "$SHARED_BLM") == $(stat -Lc %s "$BLM_SOURCE") ]]; then BLM=$SHARED_BLM; fi
nvidia-smi -L
df -h /tmp
(
  flock 9
  for file in diffusion_pytorch_model.safetensors.index.json diffusion_pytorch_model-00001-of-00003.safetensors diffusion_pytorch_model-00002-of-00003.safetensors diffusion_pytorch_model-00003-of-00003.safetensors Wan2.2_VAE.pth; do
    if [[ ! -s "$WAN/$file" ]]; then
      rsync -aL --partial "$WAN_SOURCE/$file" "$WAN/$file.partial"
      mv "$WAN/$file.partial" "$WAN/$file"
    fi
  done
  if [[ ! -s "$BLM" ]] || [[ $(stat -c %s "$BLM") != $(stat -Lc %s "$BLM_SOURCE") ]]; then
    rsync -aL --partial "$BLM_SOURCE" "$BLM.partial"
    mv "$BLM.partial" "$BLM"
  fi
  if [[ "$METHOD" == dino ]] && { [[ ! -s "$DINO/config.json" ]] || { [[ ! -s "$DINO/model.safetensors" ]] && [[ ! -s "$DINO/pytorch_model.bin" ]]; }; }; then
    mkdir -p "$DINO"
    rsync -aL --partial "$DINO_SOURCE/" "$DINO/"
  fi
) 9>"$CACHE/staging.lock"
RUNTIME=$OUT/launch/runtime_$SLURM_JOB_ID.yaml
python - "$OUT/config.yaml" "$RUNTIME" "$WAN" "$BLM" "$DINO" <<'PY'
import sys,yaml
from pathlib import Path
source,destination,wan,blm,dino=sys.argv[1:]
config=yaml.safe_load(Path(source).read_text())
config['model']['model_paths']=wan
config['output']['ckpt_path']=blm
if 'dinov2_amortized_context' in config:
    config['dinov2_amortized_context']['dinov2_model_path']=dino
Path(destination).write_text(yaml.safe_dump(config,sort_keys=False))
PY
END=$(squeue -h -j "$SLURM_JOB_ID" -o '%e')
export BWM_STANDARD_DEADLINE_EPOCH=$(( $(date -d "$END" +%s) - 1800 ))
printf '%s\n' "$SLURM_JOB_ID" > "$OUT/slurm_job_id.txt"
FRAME_ARGS=()
if python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1])).get("node_frame_cache",False))' "$OUT/run_plan.json"; then
  FRAME_CACHE=$(mktemp -d "/tmp/$USER/fixed-baseline-frames-$SLURM_JOB_ID.XXXXXX")
  cleanup_frame_cache() {
    rm -f -- "$FRAME_CACHE/frames.npy" "$FRAME_CACHE/index.json" "$FRAME_CACHE/index.json.partial"
    rmdir -- "$FRAME_CACHE" || true
  }
  trap cleanup_frame_cache EXIT
  python scripts/methods/train_fixed_actions_cached_baselines.py stage --method "$METHOD" \
    --output-dir "$OUT" --frame-cache "$FRAME_CACHE"
  FRAME_ARGS=(--frame-cache "$FRAME_CACHE")
fi
accelerate launch --multi_gpu --num_processes 2 --num_machines 1 --mixed_precision bf16 \
  --dynamo_backend no --main_process_port "$((18000 + SLURM_JOB_ID % 30000))" \
  scripts/methods/train_fixed_actions_cached_baselines.py train --method "$METHOD" \
  --output-dir "$OUT" --runtime-config "$RUNTIME" "${FRAME_ARGS[@]}"
python scripts/methods/train_fixed_actions_cached_baselines.py finalize --method "$METHOD" --output-dir "$OUT"

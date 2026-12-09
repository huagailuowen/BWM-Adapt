#!/usr/bin/env bash
#SBATCH --job-name=fric-online-switch
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export PYTHONPATH="$REPO:$REPO/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled PYTHONUNBUFFERED=1 TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch
OUT=${1:?online output directory required}
if [[ -f "$OUT/.evaluation_complete" ]]; then exit 0; fi
python scripts/evaluation/event80_online_friction_switch.py prepare --output-dir "$OUT"
CACHE=/tmp/$USER/bwm_shared
WAN=$CACHE/Wan2.2-TI2V-5B
FILES=(diffusion_pytorch_model.safetensors.index.json diffusion_pytorch_model-00001-of-00003.safetensors diffusion_pytorch_model-00002-of-00003.safetensors diffusion_pytorch_model-00003-of-00003.safetensors Wan2.2_VAE.pth)
for candidate in "$WAN" /tmp/$USER/bwm_shared_cache/Wan2.2-TI2V-5B; do
  complete=true
  for file in "${FILES[@]}"; do if [[ ! -s "$candidate/$file" ]]; then complete=false; fi; done
  if [[ "$complete" == true ]]; then WAN=$candidate; break; fi
done
SOURCE=$REPO/outputs/friction80_fixed_actions_mainview_c32_2gpu_6e8a_active35_20261108/protected_checkpoints/step-12000/step-12000.safetensors
CHECKPOINT=$CACHE/event80_checkpoints/fixed_actions_main120_161154_step12000.safetensors
mkdir -p "$CACHE" "$WAN" "$(dirname "$CHECKPOINT")"
nvidia-smi -L
df -h /tmp
(
  flock 9
  for file in "${FILES[@]}"; do
    if [[ ! -s "$WAN/$file" ]]; then
      rsync -aL --partial "models/Wan2.2-TI2V-5B/$file" "$WAN/$file.partial"
      mv "$WAN/$file.partial" "$WAN/$file"
    fi
  done
) 9>"$CACHE/staging.lock"
(
  flock 8
  if [[ ! -s "$CHECKPOINT" ]] || [[ $(stat -c %s "$CHECKPOINT") != $(stat -Lc %s "$SOURCE") ]]; then
    rsync -aL --partial "$SOURCE" "$CHECKPOINT.partial"
    mv "$CHECKPOINT.partial" "$CHECKPOINT"
  fi
) 8>"$CHECKPOINT.lock"
printf '%s\n' "$SLURM_JOB_ID" > "$OUT/slurm_job_id.txt"
if [[ ! -f "$OUT/.raw_complete" ]]; then
  python scripts/evaluation/event80_online_friction_switch.py infer --output-dir "$OUT" \
    --model-path "$WAN" --checkpoint "$CHECKPOINT"
fi
if [[ ! -f "$OUT/.metrics_complete" ]]; then
  python scripts/evaluation/evaluate_event80_benchmark.py --config "$OUT/protocol/evaluation_config.yaml"
  touch "$OUT/.metrics_complete"
fi
python scripts/evaluation/event80_online_friction_switch.py finish --output-dir "$OUT"

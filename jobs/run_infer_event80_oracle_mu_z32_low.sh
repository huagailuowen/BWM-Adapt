#!/usr/bin/env bash
#SBATCH --job-name=event80-oracle-infer
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=${1:?Usage: sbatch this-script OUTPUT_DIR}
if [[ -f "$OUT/.complete" ]]; then exit 0; fi
python scripts/evaluation/prepare_event80_oracle_inference.py prepare --output-dir "$OUT"
CACHE=/tmp/$USER/bwm_shared
WAN=$CACHE/Wan2.2-TI2V-5B
SOURCE=outputs/method_benchmarks/pushbox_friction_event80/oracle_mu_z32_train_job_159466/checkpoints/step-6622.safetensors
CHECKPOINT=$CACHE/event80_checkpoints/oracle_mu_z32_step6622.safetensors
mkdir -p "$WAN" "$(dirname "$CHECKPOINT")"
nvidia-smi -L
df -h /tmp
(
  flock 9
  complete=true
  for file in diffusion_pytorch_model.safetensors.index.json diffusion_pytorch_model-00001-of-00003.safetensors diffusion_pytorch_model-00002-of-00003.safetensors diffusion_pytorch_model-00003-of-00003.safetensors Wan2.2_VAE.pth; do
    if [[ ! -s "$WAN/$file" ]]; then complete=false; fi
  done
  if [[ "$complete" != true ]]; then rsync -aL --partial models/Wan2.2-TI2V-5B/ "$WAN/"; fi
) 9>"$CACHE/staging.lock"
(
  flock 8
  if [[ ! -s "$CHECKPOINT" ]] || [[ $(stat -c %s "$CHECKPOINT") != $(stat -Lc %s "$SOURCE") ]]; then
    rsync -aL --partial "$SOURCE" "$CHECKPOINT.partial"
    mv "$CHECKPOINT.partial" "$CHECKPOINT"
  fi
) 8>"$CHECKPOINT.lock"
source "$OUT/protocol/indices.env"
printf '%s\n' "$SLURM_JOB_ID" > "$OUT/slurm_job_id.txt"
python scripts/infer.py --config "$OUT/protocol/inference_config.yaml" \
  --model_paths "$WAN" --ckpt_path "$CHECKPOINT" --output_path "$OUT/raw/predictions" \
  --sample_indices "$ALL_INDICES" --skip_existing --num_inference_steps 25 \
  --cfg_scale 1 --fps 20 --quality 6 --seed 20260708
python scripts/evaluation/evaluate_event80_benchmark.py --config "$OUT/protocol/evaluation_config.yaml"
python scripts/evaluation/prepare_event80_oracle_inference.py finish --output-dir "$OUT"

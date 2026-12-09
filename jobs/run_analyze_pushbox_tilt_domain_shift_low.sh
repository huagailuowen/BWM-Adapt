#!/usr/bin/env bash
#SBATCH --job-name=tilt-wan-features
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
OUT=outputs/infer_pushbox_tilt_15env_event80_step7272_k1_20261106/assessment/domain_shift
if [[ -f "$OUT/.vae_features_complete" ]]; then exit 0; fi
CACHE=/tmp/$USER/bwm_shared
VAE=$CACHE/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
mkdir -p "$(dirname "$VAE")"
(
  flock 9
  SOURCE=models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
  if [[ ! -s "$VAE" ]] || [[ $(stat -c %s "$VAE") != $(stat -Lc %s "$SOURCE") ]]; then
    rsync -aL --partial "$SOURCE" "$VAE.partial"
    mv "$VAE.partial" "$VAE"
  fi
) 9>"$CACHE/staging.lock"
python -u scripts/evaluation/analyze_pushbox_tilt_domain_shift.py --output-dir "$OUT" --vae-path "$VAE"

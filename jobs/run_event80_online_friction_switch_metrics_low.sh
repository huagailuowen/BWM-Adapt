#!/usr/bin/env bash
#SBATCH --job-name=fric-online-score
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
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
if [[ ! -f "$OUT/.raw_complete" ]]; then
  printf 'Metrics-only recovery requires completed raw inference: %s\n' "$OUT" >&2
  exit 1
fi
python scripts/evaluation/event80_online_friction_switch.py prepare --output-dir "$OUT"
printf '%s\n' "$SLURM_JOB_ID" > "$OUT/scoring_job_id.txt"
if [[ ! -f "$OUT/.metrics_complete" ]]; then
  python scripts/evaluation/evaluate_event80_benchmark.py --config "$OUT/protocol/evaluation_config.yaml"
  touch "$OUT/.metrics_complete"
fi
python scripts/evaluation/event80_online_friction_switch.py finish --output-dir "$OUT"

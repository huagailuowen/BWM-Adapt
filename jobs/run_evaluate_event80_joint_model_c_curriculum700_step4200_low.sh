#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-joint4200-metric
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch

METHOD_ROOT=results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1/methods/joint_model_latent_training_curriculum700/step_4200/seed_20260708
QUERY_ROOT=$METHOD_ROOT/inference_time/query_raw
PREDICTIONS=$METHOD_ROOT/predictions
CONFIG=configs/evaluation/event80/joint_model_c_curriculum700_step4200_complete.yaml
mkdir -p "$PREDICTIONS" "$TORCH_HOME" logs/slurm

while IFS= read -r -d '' source; do
  ln -sfn "$(realpath "$source")" "$PREDICTIONS/$(basename "$source")"
done < <(find "$QUERY_ROOT" -type f -name '*.mp4' -print0)

prediction_count=$(find "$PREDICTIONS" -maxdepth 1 -type l -name '*.mp4' | wc -l)
if [[ "$prediction_count" -ne 90 ]]; then
  echo "[fatal] expected 90 query predictions, found $prediction_count" >&2
  exit 4
fi

echo "[evaluate] predictions=$prediction_count config=$CONFIG"
exec .venv/bin/python scripts/evaluation/evaluate_event80_benchmark.py --config "$CONFIG"

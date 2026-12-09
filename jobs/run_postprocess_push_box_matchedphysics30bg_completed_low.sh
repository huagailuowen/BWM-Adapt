#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pb30a20-metrics
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO"
export PYTHONUNBUFFERED=1

ROOT=results/pushbox_multibackground/matchedphysics30bg_active20_id5_ood5_k1_oracle_informative_support25_60_v1/methods
CONFIGS=(
  "$ROOT/standard_pooled_wm/step_5000/seed_20260903/benchmark_config.yaml"
  "$ROOT/dinov2_concat_mlp_random_k1k2/step_6000/seed_20260903/benchmark_config.yaml"
  "$ROOT/ours/step_4400/seed_20260903/benchmark_config.yaml"
)

for config in "${CONFIGS[@]}"; do
  test -s "$config" || { echo "[fatal] missing $config" >&2; exit 3; }
  .venv/bin/python scripts/evaluation/evaluate_event80_benchmark.py --config "$config"
done

touch results/pushbox_multibackground/matchedphysics30bg_active20_id5_ood5_k1_oracle_informative_support25_60_v1/metrics/completed_methods_postprocess.complete
echo "[done] Standard, DINOv2, and Ours metrics"

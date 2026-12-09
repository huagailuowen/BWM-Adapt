#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=simtrack-audit
#SBATCH -p yejin-lo
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1

state_roots=(
  results/gravity/gravity80_same_environment_actions_89519/methods/ours/action_evaluation/states/sim_rgb_v1
  results/gravity/gravity80_same_environment_actions_89519/methods/ours/video_metrics/states/sim_rgb_v1
  results/gravity/gravity80_same_environment_actions_89519/methods/standard_pooled_wm/step_5218/seed_20260712/action_evaluation/states/sim_rgb_v1
  results/gravity/gravity80_same_environment_actions_89519/methods/standard_pooled_wm/step_5218/seed_20260712/video_metrics/states/sim_rgb_v1
  results/mass_collision/linear_theory_distance_grid_id10_k1_oracle_informative_support25_60_uniform_v2/methods/ours/step_3848/seed_20260719/action_evaluation/states/sim_rgb_v1
  results/mass_collision/linear_theory_distance_grid_id10_k1_oracle_informative_support25_60_uniform_v2/methods/ours/step_3848/seed_20260719/video_metrics/states/sim_rgb_v1
  results/mass_collision/linear_theory_distance_grid_id10_k1_oracle_informative_support25_60_uniform_v2/methods/standard_pooled_wm/step_5225/seed_20260719/action_evaluation/states/sim_rgb_v1
  results/mass_collision/linear_theory_distance_grid_id10_k1_oracle_informative_support25_60_uniform_v2/methods/standard_pooled_wm/step_5225/seed_20260719/video_metrics/states/sim_rgb_v1
  results/mass_friction/joint100_same_environment_actions_91479/methods/ours/action_evaluation/states/sim_rgb_v1
  results/mass_friction/joint100_same_environment_actions_91479/methods/ours/video_metrics/states/sim_rgb_v1
  results/mass_friction/joint100_same_environment_actions_91479/methods/standard_pooled_wm/step_3277/seed_20260719/id/action_evaluation/states/sim_rgb_v1
  results/mass_friction/joint100_same_environment_actions_91479/methods/standard_pooled_wm/step_3277/seed_20260719/id/video_metrics/states/sim_rgb_v1
  results/mass_friction/joint100_same_environment_actions_91479/methods/standard_pooled_wm/step_3277/seed_20260719/ood/action_evaluation/states/sim_rgb_v1
  results/mass_friction/joint100_same_environment_actions_91479/methods/standard_pooled_wm/step_3277/seed_20260719/ood/video_metrics/states/sim_rgb_v1
  results/mass_balance/fixed_pose_dense15_boundary_104381/methods/ours/action_evaluation/states/sim_rgb_v1
  results/mass_balance/fixed_pose_dense15_boundary_104381/methods/ours/video_metrics/states/sim_rgb_v1
  results/mass_balance/fixed_pose_dense15_boundary_104381/methods/standard_pooled_wm/step_8000/seed_20260722/action_evaluation/states/sim_rgb_v1
  results/mass_balance/fixed_pose_dense15_boundary_104381/methods/standard_pooled_wm/step_8000/seed_20260722/video_metrics/states/sim_rgb_v1
)

args=()
for path in "${state_roots[@]}"; do
  [[ -d "$path" ]] || { echo "Missing canonical state root: $path" >&2; exit 1; }
  args+=(--state-root "$path")
done

.venv/bin/python scripts/evaluation/audit_sim_rgb_tracking.py \
  "${args[@]}" \
  --output results/sim_standard_pooled_vs_ours_v1/sim_rgb_v1_tracking_audit.json

.venv/bin/python - <<'PY'
import json
from pathlib import Path

path = Path("results/sim_standard_pooled_vs_ours_v1/sim_rgb_v1_tracking_audit.json")
report = json.loads(path.read_text())
count = int(report.get("anomaly_count", 0))
if count:
    raise SystemExit(f"Tracking audit failed with {count} anomalies: {path}")
print(f"Tracking audit passed: {report.get('state_root_count', 0)} state roots, 0 anomalies")
PY

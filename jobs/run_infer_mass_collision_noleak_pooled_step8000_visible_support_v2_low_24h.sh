#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=massnl-pool-v2
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch

EVAL_CONFIG=configs/evaluation/action_tasks/standard_pooled_wm/mass_collision_noleak_step8000_visible_support_v2.yaml
CKPT=outputs/method_benchmarks/mass_collision_noleak_original20/standard_pooled_wm/seed_20260827/checkpoints/step-8000.safetensors
META=data/mass_collision_noleak_original20_mainview_bwm_full61_20260827/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass/libero_two_box_collision_9speed_30mass_linear_theory_distance_noleak_270eps_lerobot_2026-08-27_hai-machine
PROTOCOL=results/mass_collision/noleak_original20_grid_id10_k1_fullrange_visible_or_min_action_v3/protocol
ROOT=results/mass_collision/noleak_original20_grid_id10_k1_fullrange_visible_or_min_action_v3/methods/standard_pooled_wm/step_8000/seed_20260827

for required in "$CKPT" "$PROTOCOL/transfer_plan.json"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 1; }
done

CACHE=/tmp/${USER}/bwm_shared_cache
LOCAL=/tmp/${USER}/massnl_pool_v2_${SLURM_JOB_ID}
MODEL=$CACHE/Wan2.2-TI2V-5B
mkdir -p "$CACHE" "$LOCAL" "$ROOT/transfer/grids_support_plus_queries"
(
  flock 9
  if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then
    mkdir -p "$MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"
    touch "$MODEL/.copy_complete"
  fi
) 9>"$CACHE/Wan2.2-TI2V-5B.lock"
rsync -a "$CKPT" "$LOCAL/step-8000.safetensors"

.venv/bin/python scripts/evaluation/infer_standard_pooled_transfer.py \
  --config "$EVAL_CONFIG" --model-paths "$MODEL" --checkpoint "$LOCAL/step-8000.safetensors"

.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path "$META" --dataset-root "$BASE" --transfer-plan "$ROOT/transfer/transfer_plan.json" \
  --prediction-root "$ROOT/transfer/raw" --output-dir "$ROOT/transfer/grids_support_plus_queries" \
  --width 224 --height 224 --fps 20 --quality 6

echo "[done] pooled=$ROOT"

#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=lsphy-pool-grid
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

STEP=3289
CONFIG=configs/evaluation/action_tasks/standard_pooled_wm/lightswitch_physicalpress_step3289_all4env_support8_query15_v1.yaml
CKPT=outputs/method_benchmarks/lightswitch_physicalpress33jitter11to22_maincam/standard_pooled_wm/seed_20260827/checkpoints/step-$STEP.safetensors
PROTOCOL=results/lightswitch/physicalpress33_all4env_support8_query15_v1/protocol
ROOT=results/lightswitch/physicalpress33_all4env_support8_query15_v1/methods/standard_pooled_wm/step_$STEP/seed_20260828
OLD_RAW=results/lightswitch/physicalpress33jitter11to22_maincam_stage1_stage2_v1/methods/standard_pooled_wm/step_$STEP/seed_20260828/raw
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_random_initial_absolute_eef_200eps_hai-machine_lerobot
META=data/lightswitch_randominitial_absolute_eef_physicalpress33jitter11to22_maincam_group20_20260827/physical_press_event_group20_train.jsonl

for required in "$CKPT" "$PROTOCOL/transfer_plan.json" "$META"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 3; }
done
SHARED=/tmp/$USER/bwm_shared_cache
MODEL=$SHARED/Wan2.2-TI2V-5B
LOCAL_CKPT=$SHARED/trained_ckpts/lightswitch-physicalpress-pooled-step-$STEP.safetensors
mkdir -p "$MODEL" "$SHARED/trained_ckpts" "$ROOT/transfer/flat" \
  "$ROOT/transfer/grids_support_plus_queries"
(
  flock 9
  if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then
    rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"
    touch "$MODEL/.copy_complete"
  fi
) 9>"$SHARED/Wan2.2-TI2V-5B.lock"
(
  flock 8
  if [[ ! -s "$LOCAL_CKPT" ]]; then rsync -a "$CKPT" "$LOCAL_CKPT"; fi
) 8>"$SHARED/trained_ckpts/lightswitch-physicalpress-pooled-step-$STEP.lock"

for old_video in "$OLD_RAW"/*.mp4; do
  [[ -e "$old_video" ]] || continue
  destination=$ROOT/transfer/flat/$(basename "$old_video")
  if [[ ! -e "$destination" ]]; then ln "$old_video" "$destination" 2>/dev/null || cp -p "$old_video" "$destination"; fi
done

.venv/bin/python scripts/evaluation/infer_standard_pooled_transfer.py \
  --config "$CONFIG" --model-paths "$MODEL" --checkpoint "$LOCAL_CKPT"
.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path "$META" --dataset-root "$BASE" \
  --transfer-plan "$ROOT/transfer/transfer_plan.json" \
  --prediction-root "$ROOT/transfer/raw" \
  --output-dir "$ROOT/transfer/grids_support_plus_queries" \
  --width 224 --height 224 --fps 30 --quality 6
echo "[done] formal pooled LightSwitch grid root=$ROOT"

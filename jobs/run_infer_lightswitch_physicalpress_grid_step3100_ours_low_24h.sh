#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=lsphy-ours-grid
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

MODEL_STEP=3100
CONFIG=configs/train/train_lightswitch_physicalpress33jitter11to22_maincam_group20_c32_3wave1400_actions8_stage1_4500.yaml
TRAIN_ROOT=outputs/lightswitch_physicalpress33jitter11to22_maincam_group20_c32_3wave1400_actions8_high2gpu_107549
CKPT=$TRAIN_ROOT/step-$MODEL_STEP.safetensors
TABLE=$TRAIN_ROOT/step-$MODEL_STEP.context_table.json
META=data/lightswitch_randominitial_absolute_eef_physicalpress33jitter11to22_maincam_group20_20260827/physical_press_event_group20_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_random_initial_absolute_eef_200eps_hai-machine_lerobot
PROTOCOL=results/lightswitch/physicalpress33_all4env_support8_query15_v1/protocol
ROOT=results/lightswitch/physicalpress33_all4env_support8_query15_v1/methods/ours/step_$MODEL_STEP/seed_20260828
SOURCE_RAW=$ROOT/adapted_sources_raw
TRANSFER=$ROOT/transfer
OLD_ROOT=results/lightswitch/physicalpress33jitter11to22_maincam_stage1_stage2_v1/methods/ours/step_$MODEL_STEP/seed_20260828
EVAL_CONFIG=configs/evaluation/action_tasks/lightswitch_physicalpress_step3100_all4env_support8_query15_v1.yaml
ACTIVE=4,8,12,19,3,7,13,18

for required in "$CKPT" "$TABLE" "$META" "$PROTOCOL/source_indices.txt" \
  "$PROTOCOL/target_indices_by_source.txt" "$PROTOCOL/transfer_plan.json"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 3; }
done
SOURCES=$(cat "$PROTOCOL/source_indices.txt")
TARGETS=$(cat "$PROTOCOL/target_indices_by_source.txt")

SHARED=/tmp/$USER/bwm_shared_cache
MODEL=$SHARED/Wan2.2-TI2V-5B
LOCAL_CKPT=$SHARED/trained_ckpts/lightswitch-physicalpress-step-$MODEL_STEP.safetensors
LOCAL_TABLE=$SHARED/trained_ckpts/lightswitch-physicalpress-step-$MODEL_STEP.context_table.json
mkdir -p "$MODEL" "$SHARED/trained_ckpts" "$SOURCE_RAW" "$TRANSFER/raw" \
  "$TRANSFER/grids_support_plus_queries"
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
  if [[ ! -s "$LOCAL_TABLE" ]]; then rsync -a "$TABLE" "$LOCAL_TABLE"; fi
) 8>"$SHARED/trained_ckpts/lightswitch-physicalpress-step-$MODEL_STEP.lock"

if [[ ! -e "$ROOT/formal_resume_seed.complete" ]]; then
  .venv/bin/python - "$OLD_ROOT" "$ROOT" "$SOURCE_RAW" "$SOURCES" <<'PY'
import json
import os
import re
import shutil
import sys
from pathlib import Path

old_root, new_root, output_dir = map(Path, sys.argv[1:4])
sources = {int(value) for value in sys.argv[4].split(",") if value.strip()}
old_rows = []
trajectory = old_root / "context_trajectory.jsonl"
if trajectory.exists():
    old_rows = [json.loads(line) for line in trajectory.read_text().splitlines() if line.strip()]
by_source = {}
for row in old_rows:
    index = int(row["sample_index"])
    if index in sources:
        by_source.setdefault(index, []).append(row)

kept = []
output_dir.mkdir(parents=True, exist_ok=True)
for source in sorted(sources):
    candidates = sorted((old_root / "stage2_mean_active_fixedt500_raw").glob(f"sample{source:04d}_*.mp4"))
    rows = sorted(by_source.get(source, []), key=lambda row: int(row["inner_step"]))
    if not candidates or not rows or int(rows[-1]["inner_step"]) < 80:
        continue
    destination = output_dir / candidates[0].name
    if not destination.exists():
        try:
            os.link(candidates[0], destination)
        except OSError:
            shutil.copy2(candidates[0], destination)
    kept.extend(rows)
if kept and not (new_root / "context_trajectory.jsonl").exists():
    (new_root / "context_trajectory.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in kept)
    )
print(f"[seed] reused_sources={sorted({int(row['sample_index']) for row in kept})}")
PY
  touch "$ROOT/formal_resume_seed.complete"
fi

if [[ ! -e "$ROOT/inference.complete" ]]; then
  echo "[run] formal LightSwitch grid sources=$SOURCES queries=60 one_model_load=true"
  .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$CONFIG" --model_paths "$MODEL" --ckpt_path "$LOCAL_CKPT" \
    --dataset_metadata_path "$META" --dataset_base_path "$BASE" \
    --stage2_ckpt_path "$LOCAL_CKPT" --support_metadata_path "$META" \
    --ttt_support_lightswitch_per_condition 2 --ttt_support_gradient_accumulation \
    --ttt_adapt_scope context --ttt_context_fp32 \
    --ttt_initial_context_table_path "$LOCAL_TABLE" --ttt_context_table_path "$LOCAL_TABLE" \
    --ttt_context_active_values "$ACTIVE" \
    --ttt_context_trajectory_path "$ROOT/context_trajectory.jsonl" \
    --ttt_context_pca_output_path "$ROOT/context_trajectory_pca.svg" \
    --resume_context_trajectory --skip_existing --stage2_fixed_timestep_index 500 \
    --frame_stride 1 --sample_indices "$SOURCES" --output_path "$SOURCE_RAW" \
    --comparison_output_path "$ROOT/internal_comparisons_unused" \
    --ttt_transfer_targets_by_source "$TARGETS" \
    --ttt_transfer_output_path "$TRANSFER/raw" \
    --ttt_transfer_plan_output_path "$TRANSFER/transfer_plan.json" \
    --ttt_transfer_skip_existing \
    --stage2_inner_steps 80 --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule "3.0:20,1.5:20,0.5:20,0.15:20" \
    --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
    --num_inference_steps 25 --cfg_scale 1 --fps 30 --quality 6 --seed 20260828
  touch "$ROOT/inference.complete"
else
  echo "[resume] formal inference already complete; skip model load"
fi

.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path "$META" --dataset-root "$BASE" \
  --transfer-plan "$TRANSFER/transfer_plan.json" --prediction-root "$TRANSFER/raw" \
  --output-dir "$TRANSFER/grids_support_plus_queries" \
  --width 224 --height 224 --fps 30 --quality 6
.venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py --config "$EVAL_CONFIG"
.venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
  --config "$EVAL_CONFIG" --lpips --lpips-net alex --lpips-device cuda
echo "[done] formal Ours LightSwitch grid root=$ROOT"

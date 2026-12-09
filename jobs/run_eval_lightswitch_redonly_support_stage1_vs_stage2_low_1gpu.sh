#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls-redsup-zcmp
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=haic-hgx-4
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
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
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

MODEL_STEP=3100
SOURCE=1211
SUPPORTS=372,1170,1163,1025,623,834,60,860
TRANSFER_SPEC="$SOURCE:$SUPPORTS"
CONFIG=configs/train/train_lightswitch_physicalpress33jitter11to22_maincam_group20_c32_3wave1400_actions8_stage1_4500.yaml
TRAIN_ROOT=outputs/lightswitch_physicalpress33jitter11to22_maincam_group20_c32_3wave1400_actions8_high2gpu_107549
CKPT=$TRAIN_ROOT/step-$MODEL_STEP.safetensors
TABLE=$TRAIN_ROOT/step-$MODEL_STEP.context_table.json
META=data/lightswitch_randominitial_absolute_eef_physicalpress33jitter11to22_maincam_group20_20260827/physical_press_event_group20_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_random_initial_absolute_eef_200eps_hai-machine_lerobot
FORMAL_ROOT=results/lightswitch/physicalpress33_all4env_support8_query15_v1/methods/ours/step_$MODEL_STEP/seed_20260828
FORMAL_TRAJECTORY=$FORMAL_ROOT/context_trajectory.jsonl
OUT=results/lightswitch/physicalpress33_all4env_support8_query15_v1/diagnostics/red_only_support_stage1_vs_stage2_step3100_seed20260828
STAGE1=$OUT/stage1_training_z_raw
STAGE2_SOURCE=$OUT/stage2_adapted_z_source_raw
STAGE2_TRANSFER=$OUT/stage2_adapted_z_transfer
STAGE2_FLAT=$OUT/stage2_adapted_z_flat
COMPARE=$OUT/gt_stage1_stage2
TRAJECTORY=$OUT/stage2_context_trajectory.jsonl
ACTIVE=4,8,12,19,3,7,13,18

for required in "$CKPT" "$TABLE" "$META" "$FORMAL_TRAJECTORY"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 3; }
done
mkdir -p "$STAGE1" "$STAGE2_SOURCE" "$STAGE2_TRANSFER/raw" "$STAGE2_FLAT" "$COMPARE" logs/methods

.venv/bin/python - "$FORMAL_TRAJECTORY" "$SOURCE" "$SUPPORTS" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
source = int(sys.argv[2])
expected = [int(value) for value in sys.argv[3].split(",")]
rows = [
    json.loads(line)
    for line in path.read_text().splitlines()
    if line.strip()
]
rows = [row for row in rows if int(row.get("sample_index", -1)) == source]
if not rows or int(rows[-1]["inner_step"]) != 80:
    raise SystemExit("Missing completed 80-step Red-only context trajectory.")
if list(map(int, rows[-1]["support_indices"])) != expected:
    raise SystemExit("Saved Stage2 Z was not adapted on the requested support set.")
print(f"[check] stage2 source={source} step={rows[-1]['inner_step']} supports={expected}")
PY

SHARED=/tmp/$USER/bwm_shared_cache
MODEL=$SHARED/Wan2.2-TI2V-5B
LOCAL_CKPT=$SHARED/trained_ckpts/lightswitch-physicalpress-step-$MODEL_STEP.safetensors
LOCAL_TABLE=$SHARED/trained_ckpts/lightswitch-physicalpress-step-$MODEL_STEP.context_table.json
mkdir -p "$MODEL" "$SHARED/trained_ckpts"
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

if [[ ! -e "$OUT/stage1.complete" ]]; then
  .venv/bin/python scripts/infer.py \
    --config "$CONFIG" --model_paths "$MODEL" --ckpt_path "$LOCAL_CKPT" \
    --dataset_metadata_path "$META" --dataset_base_path "$BASE" \
    --physical_context_table_path "$LOCAL_TABLE" --frame_stride 1 \
    --output_path "$STAGE1" --sample_indices "$SUPPORTS" \
    --num_inference_steps 25 --cfg_scale 1 --fps 30 --quality 6 --seed 20260828
  touch "$OUT/stage1.complete"
fi

if [[ ! -e "$OUT/stage2.complete" ]]; then
  cp "$FORMAL_TRAJECTORY" "$TRAJECTORY"
  .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$CONFIG" --model_paths "$MODEL" --ckpt_path "$LOCAL_CKPT" \
    --dataset_metadata_path "$META" --dataset_base_path "$BASE" \
    --stage2_ckpt_path "$LOCAL_CKPT" --support_metadata_path "$META" \
    --ttt_support_lightswitch_per_condition 2 --ttt_support_gradient_accumulation \
    --ttt_adapt_scope context --ttt_context_fp32 \
    --ttt_initial_context_table_path "$LOCAL_TABLE" --ttt_context_table_path "$LOCAL_TABLE" \
    --ttt_context_active_values "$ACTIVE" --ttt_context_trajectory_path "$TRAJECTORY" \
    --resume_context_trajectory --skip_existing --stage2_fixed_timestep_index 500 \
    --frame_stride 1 --sample_indices "$SOURCE" --output_path "$STAGE2_SOURCE" \
    --comparison_output_path "$OUT/internal_comparisons_unused" \
    --ttt_transfer_targets_by_source "$TRANSFER_SPEC" \
    --ttt_transfer_output_path "$STAGE2_TRANSFER/raw" \
    --ttt_transfer_plan_output_path "$STAGE2_TRANSFER/transfer_plan.json" \
    --ttt_transfer_skip_existing \
    --stage2_inner_steps 80 --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule "3.0:20,1.5:20,0.5:20,0.15:20" \
    --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
    --num_inference_steps 25 --cfg_scale 1 --fps 30 --quality 6 --seed 20260828
  touch "$OUT/stage2.complete"
fi

.venv/bin/python - "$STAGE2_TRANSFER/raw" "$STAGE2_FLAT" "$SUPPORTS" <<'PY'
import os
import shutil
import sys
from pathlib import Path

raw, flat = map(Path, sys.argv[1:3])
indices = [int(value) for value in sys.argv[3].split(",")]
source_dirs = list(raw.glob("source1211_*"))
if len(source_dirs) != 1:
    raise SystemExit(f"Expected one Stage2 transfer source directory, got {source_dirs}")
flat.mkdir(parents=True, exist_ok=True)
for index in indices:
    matches = list(source_dirs[0].glob(f"sample{index:04d}_*.mp4"))
    if len(matches) != 1:
        raise SystemExit(f"Expected one Stage2 video for sample {index}, got {matches}")
    dst = flat / matches[0].name
    if not dst.exists():
        try:
            os.link(matches[0], dst)
        except OSError:
            shutil.copy2(matches[0], dst)
PY

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage1_training_Z=$STAGE1" --pred "Stage2_adapted_Z=$STAGE2_FLAT" \
  --output-dir "$COMPARE" --indices "$SUPPORTS" \
  --width 224 --height 224 --fps 30 --quality 6

.venv/bin/python - "$META" "$BASE" "$STAGE1" "$STAGE2_FLAT" "$SUPPORTS" "$OUT/summary.json" <<'PY'
import json
import re
import sys
from pathlib import Path

import numpy as np

from scripts.evaluation.evaluate_sim_action_selection import _gt_frames, _metadata, _outcome
from wan_video_action.evaluation.io import read_video_frames
from wan_video_action.evaluation.sim_task_extractors import extract_sim_task_state

meta_path, dataset_root, stage1_root, stage2_root = map(Path, sys.argv[1:5])
indices = [int(value) for value in sys.argv[5].split(",")]
output = Path(sys.argv[6])
rows = _metadata(meta_path)
settings = {
    "main_view_width": 224,
    "light_roi": (98, 108, 151, 166),
    "yellow_threshold": 0.35,
    "fps": 10.0,
}
outcome_settings = {"terminal_window": 5, "yellow_threshold": 0.35}

def prediction(root, index):
    matches = list(root.glob(f"sample{index:04d}_*.mp4"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one prediction for sample {index} in {root}, got {matches}")
    return matches[0]

def result(frames):
    state = extract_sim_task_state("lightswitch", frames, **settings)
    outcome = _outcome("lightswitch", state, outcome_settings)
    return {
        "final_state": bool(outcome["value"]),
        "yellow_fraction": float(outcome["details"]["yellow_fraction"]),
    }

records = []
for index in indices:
    row = rows[index]
    gt = result(_gt_frames(row, dataset_root))
    s1_path = prediction(stage1_root, index)
    s2_path = prediction(stage2_root, index)
    s1 = result(np.asarray(read_video_frames(s1_path)))
    s2 = result(np.asarray(read_video_frames(s2_path)))
    records.append({
        "sample_index": index,
        "button": row.get("button_color"),
        "lamp_before": bool(row.get("lamp_before")),
        "lamp_after": bool(row.get("lamp_after")),
        "gt": gt,
        "stage1_training_z": s1,
        "stage2_adapted_z": s2,
        "stage1_correct": s1["final_state"] == gt["final_state"],
        "stage2_correct": s2["final_state"] == gt["final_state"],
        "stage1_video": str(s1_path),
        "stage2_video": str(s2_path),
    })
summary = {
    "protocol": "same 8 Red-only support clips; Stage1 training-table Z vs saved 80-step Stage2 adapted Z",
    "support_count": len(records),
    "stage1_correct": sum(record["stage1_correct"] for record in records),
    "stage2_correct": sum(record["stage2_correct"] for record in records),
    "records": records,
}
output.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY

touch "$OUT/complete"
echo "[done] $OUT"

#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=lsev-1show
#SBATCH -p yejin
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

MODEL_STEP=4100
CONTEXT_STEP=4300
CONFIG=configs/train/train_lightswitch_randominitial_absolute_eef_event33_group20_c32_3wave1400_stage1_4500.yaml
TRAIN_ROOT=outputs/lightswitch_randominitial_abs_eef_event33_group20_c32_3wave1400_high4gpu_95498
CKPT=$TRAIN_ROOT/step-4100.safetensors
TABLE=$TRAIN_ROOT/phase-0802-1738-step-004300-all_context-curriculum_phase_end.context_table.json
META=data/lightswitch_randominitial_absolute_eef_event33_group20_20260801/event_centered_group20_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_random_initial_absolute_eef_200eps_hai-machine_lerobot
ROOT=outputs/infer_lightswitch_event33_m4100_c4300_gt_stage1_stage2_95707
OUT=$ROOT/single_show_chunk_red_support
SUPPORT_META=$OUT/single_show_support.jsonl
STAGE1_RAW=$ROOT/stage1_raw
STAGE2_RAW=$OUT/stage2_raw
COMPARE=$OUT/gt_stage1_stage2
SOURCES=89,88,41,43,16,20,3,1
ADAPT_SOURCES=89,41,16,3
ACTIVE=1,6,13,19,0,7,11,17,2,9,12,18
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$SHARED_ROOT/trained_ckpts/lightswitch-event33-step-${MODEL_STEP}.safetensors
CKPT_LOCK=$SHARED_ROOT/trained_ckpts.lock

[[ -s "$CKPT" ]] || { echo "Missing model checkpoint: $CKPT" >&2; exit 3; }
[[ -s "$TABLE" ]] || { echo "Missing context table: $TABLE" >&2; exit 3; }
[[ $(find "$STAGE1_RAW" -maxdepth 1 -type f -name '*.mp4' | wc -l) -eq 8 ]] || {
  echo "Expected eight completed Stage1 predictions in $STAGE1_RAW" >&2
  exit 3
}
mkdir -p "$STAGE2_RAW" "$COMPARE" "$OUT/internal_comparisons_unused" "$SHARED_ROOT" logs/slurm

# One informative but intentionally incomplete showcase per environment:
# red button, lamp initially off, and an episode different from the query.
.venv/bin/python - "$META" "$SUPPORT_META" <<'PY'
import json
import sys
from pathlib import Path

metadata_path, output_path = map(Path, sys.argv[1:])
rows = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
specs = (
    ("neither", 2, 11),
    ("red_only", 7, 5),
    ("blue_only", 11, 2),
    ("both", 19, 0),
)
selected = []
manifest = []
for causal_class, group_id, query_episode in specs:
    candidates = [
        (index, row)
        for index, row in enumerate(rows)
        if int(row["context_group_id"]) == group_id
        and str(row["causal_class"]) == causal_class
        and str(row["button_color"]) == "red"
        and int(row["lamp_before"]) == 0
        and int(row["episode_index"]) != query_episode
    ]
    if not candidates:
        raise ValueError(f"No single-show candidate for {causal_class}/g{group_id}")
    original_index, row = candidates[0]
    copied = dict(row)
    copied["original_metadata_index"] = original_index
    selected.append(copied)
    manifest.append(
        {
            "causal_class": causal_class,
            "context_group_id": group_id,
            "query_episode": query_episode,
            "support_original_index": original_index,
            "support_episode": int(row["episode_index"]),
            "button_color": row["button_color"],
            "lamp_before": int(row["lamp_before"]),
            "lamp_after": int(row["lamp_after"]),
            "lamp_toggled": bool(row["lamp_toggled"]),
            "sample_id": row["sample_id"],
        }
    )
output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open("w") as handle:
    for row in selected:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
(output_path.parent / "single_show_support_manifest.json").write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n"
)
PY

cat > "$OUT/experiment_manifest.txt" <<EOF
model_step=$MODEL_STEP
context_step=$CONTEXT_STEP
comparison=GT,Stage1_endpoint,Stage2_single_show
stage2_initial_context=mean_of_12_active_contexts
support_count_per_environment=1
support_policy=red_button_lamp_initially_off_from_non_query_episode
scientific_scope=red_causal_bit_observed_blue_causal_bit_unobserved
stage2_fixed_timestep_index=500
stage2_schedule=3.0:20,1.5:20,0.5:20,0.15:20
stage2_context_dtype=fp32
stage2_context_regularization=0.001
source_indices=$SOURCES
EOF

(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" ]]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$SHARED_ROOT/Wan2.2-TI2V-5B.lock"
(
  flock 8
  if [[ ! -s "$LOCAL_CKPT" ]]; then
    mkdir -p "$(dirname "$LOCAL_CKPT")"
    for candidate in \
      /tmp/$USER/lightswitch_event33_95707_xfer_95736/model-step-4100.safetensors \
      /tmp/$USER/lightswitch_event33_m4100_c4300_95707/model-step-4100.safetensors; do
      if [[ -s "$candidate" ]]; then
        ln "$candidate" "$LOCAL_CKPT"
        break
      fi
    done
    [[ -s "$LOCAL_CKPT" ]] || rsync -a "$CKPT" "$LOCAL_CKPT"
  fi
) 8>"$CKPT_LOCK"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$SUPPORT_META" \
  --support_count 1 \
  --ttt_support_gradient_accumulation \
  --ttt_adapt_scope context \
  --ttt_context_fp32 \
  --ttt_initial_context_table_path "$TABLE" \
  --ttt_context_table_path "$TABLE" \
  --ttt_context_active_values "$ACTIVE" \
  --ttt_context_trajectory_path "$OUT/context_trajectory.jsonl" \
  --stage2_fixed_timestep_index 500 \
  --frame_stride 1 \
  --sample_indices "$SOURCES" \
  --output_path "$STAGE2_RAW" \
  --comparison_output_path "$OUT/internal_comparisons_unused" \
  --stage2_inner_steps 80 \
  --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:20,1.5:20,0.5:20,0.15:20" \
  --stage2_inner_grad_clip 1.0 \
  --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 \
  --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 30 \
  --quality 6 \
  --seed 20260803

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Stage1=$STAGE1_RAW" \
  --pred "Stage2_one_show=$STAGE2_RAW" \
  --output-dir "$COMPARE" \
  --indices "$SOURCES" \
  --width 224 \
  --height 224 \
  --fps 30 \
  --quality 6

.venv/bin/python scripts/analyze_lightswitch_context_endpoints_pca.py \
  --table-path "$TABLE" \
  --trajectory-path "$OUT/context_trajectory.jsonl" \
  --metadata-path "$META" \
  --active-groups "$ACTIVE" \
  --source-indices "$ADAPT_SOURCES" \
  --output-png "$OUT/context_pca_circle_triangle.png" \
  --output-svg "$OUT/context_pca_circle_triangle.svg" \
  --output-csv "$OUT/context_pca_circle_triangle.csv" \
  --title "LightSwitch context 4300: Stage2 with one red-button showcase"

find "$COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT/comparison_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT/comparison_videos.txt") output=$OUT"

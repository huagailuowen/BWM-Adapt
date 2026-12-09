#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=massnl-ours-inf
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

CONFIG=configs/train/train_mass20of30_collision_noleak_mainview_full61_curriculum_c32_old_random_stage1_4300.yaml
TRAIN_ROOT=outputs/mass20of30_collision_noleak_mainview_c32_oldrandom_s1_107470
CKPT=${TRAIN_ROOT}/step-4300.safetensors
TABLE=${TRAIN_ROOT}/step-4300.context_table.json
META=data/mass_collision_noleak_original20_mainview_bwm_full61_20260827/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass/libero_two_box_collision_9speed_30mass_linear_theory_distance_noleak_270eps_lerobot_2026-08-27_hai-machine

EVALUATION_ID=noleak_original20_grid_id10_k1_oracle_informative_support25_60_uniform_v1
RESULT_ROOT=results/mass_collision/${EVALUATION_ID}
PROTOCOL_DIR=${RESULT_ROOT}/protocol
OUT_DIR=${RESULT_ROOT}/methods/ours/step_4300/seed_20260827
STAGE1_RAW=${OUT_DIR}/stage1_raw
STAGE2_RAW=${OUT_DIR}/stage2_raw
SUPPORT_COMPARE=${OUT_DIR}/support_gt_stage1_stage2
TRANSFER_ROOT=${OUT_DIR}/same_mass_other_actions
LOCAL_ROOT=/tmp/${USER}/massnl_ours_info_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock

for required in "$CKPT" "$TABLE" "$META"; do
  if [ ! -s "$required" ]; then
    echo "[fatal] required final training artifact is missing: $required" >&2
    exit 1
  fi
done

mkdir -p "$PROTOCOL_DIR" "$STAGE1_RAW" "$STAGE2_RAW" "$SUPPORT_COMPARE" \
  "$TRANSFER_ROOT/raw" "$TRANSFER_ROOT/grids" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

LOCAL_CKPT=${LOCAL_ROOT}/step-4300.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-4300.context_table.json
rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

# Match the old informative-support protocol by physical mass and action, not
# by metadata row index. The regenerated no-leak dataset has different source
# indices, while its 20 selected mass values and nine action levels are the
# same as the predecessor experiment.
.venv/bin/python - <<PY
import json
import math
from pathlib import Path

meta_path = Path("$META")
metadata = [json.loads(line) for line in meta_path.read_text().splitlines() if line.strip()]
masses = sorted({float(row["target_mass_kg"]) for row in metadata})
if len(masses) != 20:
    raise RuntimeError(f"expected 20 selected mass groups, found {len(masses)}")

# Uniform coverage over the full 20-mass training range, including endpoints.
selected_ranks = [19, 17, 15, 13, 11, 9, 7, 5, 3, 0]
support_action_by_rank = {
    19: 8,
    17: 6,
    15: 2,
    13: 1,
    11: 0,
    9: 0,
    7: 0,
    5: 0,
    3: 0,
    0: 0,
}
quality_by_rank = {
    19: (8.000, True, "heaviest_mass_strongest_action_farthest_available"),
    17: (47.000, True, "within_target_band_closest_to_midpoint"),
    15: (49.010, True, "within_target_band_closest_to_midpoint"),
    13: (49.010, True, "within_target_band_closest_to_midpoint"),
    11: (57.009, True, "within_target_band_closest_to_midpoint"),
    9: (83.024, True, "light_mass_weakest_action_best_visible_available"),
    7: (87.023, True, "light_mass_weakest_action_best_visible_available"),
    5: (95.021, True, "light_mass_weakest_action_best_visible_available"),
    3: (96.064, False, "light_mass_weakest_action_but_offscreen"),
    0: (95.000, False, "lightest_mass_weakest_action_but_offscreen"),
}

sources = []
environments = []
for rank in selected_ranks:
    mass = masses[rank]
    support_action = support_action_by_rank[rank]
    group = [
        (index, row)
        for index, row in enumerate(metadata)
        if math.isclose(float(row["target_mass_kg"]), mass, rel_tol=1e-7, abs_tol=1e-9)
    ]
    support_matches = [item for item in group if int(item[1]["action_id"]) == support_action]
    if len(group) != 9 or len(support_matches) != 1:
        raise RuntimeError(
            f"mass={mass}: expected nine actions and one support action {support_action}; "
            f"found group={len(group)} support={len(support_matches)}"
        )
    source, row = support_matches[0]
    queries = [index for index, candidate in sorted(group, key=lambda item: int(item[1]["action_id"])) if index != source]
    displacement, final_visible, reason = quality_by_rank[rank]
    sources.append(source)
    environments.append({
        "domain": "id",
        "environment_id": f"mass_rank_{rank:02d}",
        "target_mass_rank": rank,
        "target_mass_index": int(row["target_mass_index"]),
        "target_mass_kg": mass,
        "support_indices": [source],
        "query_indices": queries,
        "selection": {
            "support_action_id": int(row["action_id"]),
            "support_action_amplitude": float(row["action_amplitude"]),
            "reference_final_displacement_px": displacement,
            "reference_final_endpoint_visible": final_visible,
            "strictly_eligible_in_matched_predecessor": final_visible and 25.0 <= displacement <= 60.0,
            "reason": reason,
        },
    })

manifest = {
    "evaluation_id": "$EVALUATION_ID",
    "dataset": "$BASE",
    "protocol": "K=1 GT-selected informative support; inference-time Z is learned once, frozen, and reused for all eight disjoint same-mass query actions",
    "support_size": 1,
    "selection_uses_ground_truth": True,
    "selection_target": {
        "metric": "red target-object centroid displacement between initial and final visible endpoints",
        "minimum_displacement_px": 25.0,
        "maximum_displacement_px": 60.0,
        "target_midpoint_px": 42.5,
        "fallbacks": "heaviest uses strongest/farthest action; saturated light masses use weakest action",
        "support_actions_transferred_from_matched_physics_predecessor": True,
    },
    "mass_selection": "10 ranks uniformly spanning the 20 active training masses",
    "environments": environments,
}

Path("$PROTOCOL_DIR/support_query_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
Path("$OUT_DIR/protocol.json").write_text(json.dumps({
    "training_job_dependency": 107470,
    "checkpoint": "$CKPT",
    "context_table": "$TABLE",
    "support_query_manifest": "$PROTOCOL_DIR/support_query_manifest.json",
    "stage2_initial_context": "training_table_mean",
    "stage2_schedule": "3.0:10,1.5:10,0.5:10,0.15:10",
    "stage2_context_dtype": "fp32",
    "stage2_adapt_scope": "context_only",
}, indent=2) + "\n")
Path("$LOCAL_ROOT/sources.txt").write_text(",".join(map(str, sources)) + "\n")
Path("$LOCAL_ROOT/active_masses.txt").write_text(",".join(f"{value:.9g}" for value in masses) + "\n")
PY

SOURCES=$(cat "$LOCAL_ROOT/sources.txt")
ACTIVE=$(cat "$LOCAL_ROOT/active_masses.txt")
echo "[protocol] source_indices=$SOURCES"

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  else
    echo "[stage] reuse shared model cache $LOCAL_MODEL"
  fi
) 9>"$MODEL_LOCK"

.venv/bin/python scripts/infer.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" --output_path "$STAGE1_RAW" \
  --sample_indices "$SOURCES" --num_inference_steps 25 --cfg_scale 1 \
  --fps 20 --quality 6 --seed 20260827

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" --support_metadata_path "$META" \
  --ttt_support_same_as_query --ttt_adapt_scope context --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_TABLE" --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/internal_full_table_context_trajectory.svg" \
  --sample_indices "$SOURCES" --output_path "$STAGE2_RAW" \
  --comparison_output_path "$OUT_DIR/internal_comparisons_unused" \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260827

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage1_oracle_mass_Z=$STAGE1_RAW" --pred "Stage2_mean_init_TTT=$STAGE2_RAW" \
  --output-dir "$SUPPORT_COMPARE" --indices "$SOURCES" \
  --width 224 --height 224 --fps 20 --quality 6

.venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
  --table-path "$LOCAL_TABLE" --trajectory-path "$OUT_DIR/context_trajectory.jsonl" \
  --active-frictions "$ACTIVE" --id-indices "$SOURCES" --ood-indices "" \
  --output-svg "$OUT_DIR/active_mass_context_trajectory.svg" \
  --output-csv "$OUT_DIR/context_direction_summary.csv" --parameter-label mass_kg \
  --title "No-leak mass collision C32: informative K=1 supports and inference-time trajectories"

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$OUT_DIR/context_trajectory.jsonl" --source_indices "$SOURCES" \
  --targets_per_source 8 --parameter_label mass_kg \
  --raw_output_path "$TRANSFER_ROOT/raw" --grid_output_path "$TRANSFER_ROOT/grids" \
  --plan_output_path "$TRANSFER_ROOT/transfer_plan.json" \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260827

find "$SUPPORT_COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/support_videos.txt"
find "$TRANSFER_ROOT/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_grid_videos.txt"
find "$TRANSFER_ROOT/raw" -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_raw_videos.txt"
echo "[summary] supports=$(wc -l < "$OUT_DIR/support_videos.txt") grids=$(wc -l < "$OUT_DIR/transfer_grid_videos.txt") transfers=$(wc -l < "$OUT_DIR/transfer_raw_videos.txt") output=$OUT_DIR"

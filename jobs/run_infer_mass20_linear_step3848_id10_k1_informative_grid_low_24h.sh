#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=masslin-id10-info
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

CONFIG=configs/train/train_mass20_collision_linear_theory_distance_full61_curriculum_c32_old_random_stage1_4300.yaml
CKPT=outputs/mass20_linear_theory_distance_full61_c32_oldrandom_s1_90515/step-3848.safetensors
TABLE=outputs/mass20_linear_theory_distance_full61_c32_oldrandom_s1_90515/step-3848.context_table.json
META=data/mass_collision_linear_theory_distance_bwm_full61_20260717/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass/libero_two_box_collision_9speed_20mass_linear_theory_distance_180eps_lerobot_2026-07-17_hai-machine

# Ten masses sampled uniformly over all 20 trained mass levels. Select the
# action closest to the 25-60 px informative band. At the heaviest endpoint,
# use the strongest/farthest action; at saturated light-mass endpoints, use
# the weakest action to maximize the visible trajectory before exit.
SOURCES=160,122,44,26,8,10,12,14,16,19
ACTIVE=0.01,0.017025580278169805,0.02465330390471554,0.03297441074216784,0.042100748212671235,0.052171169671804685,0.06336054139967279,0.07589271610104259,0.09005971766464121,0.10625098812356376,0.1249995944935468,0.14705839565530937,0.17353221408716973,0.20612224394763617,0.24761607562255922,0.30298096844942934,0.38219477517298117,0.5094335846760929,0.7675998876361894,2.0

RESULT_ROOT=results/mass_collision/linear_theory_distance_grid_id10_k1_oracle_informative_support25_60_uniform_v2
PROTOCOL_DIR=${RESULT_ROOT}/protocol
OUT_DIR=${RESULT_ROOT}/methods/ours/step_3848/seed_20260719
STAGE1_RAW=${OUT_DIR}/stage1_raw
STAGE2_RAW=${OUT_DIR}/stage2_raw
SUPPORT_COMPARE=${OUT_DIR}/support_gt_stage1_stage2
TRANSFER_ROOT=${OUT_DIR}/same_mass_other_actions
LOCAL_ROOT=/tmp/${USER}/masslin_id10_info_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
mkdir -p "$PROTOCOL_DIR" "$STAGE1_RAW" "$STAGE2_RAW" "$SUPPORT_COMPARE" \
  "$TRANSFER_ROOT/raw" "$TRANSFER_ROOT/grids" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

LOCAL_CKPT=${LOCAL_ROOT}/step-3848.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-3848.context_table.json
rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

.venv/bin/python - <<PY
import json
from pathlib import Path

metadata = [json.loads(line) for line in Path("$META").read_text().splitlines() if line.strip()]
sources = [int(value) for value in "$SOURCES".split(",")]
quality = {
    160: (8.000, True, "heaviest_mass_strongest_action_farthest_available"),
    122: (47.000, True, "within_target_band_closest_to_midpoint"),
    44: (49.010, True, "within_target_band_closest_to_midpoint"),
    26: (49.010, True, "within_target_band_closest_to_midpoint"),
    8: (57.009, True, "within_target_band_closest_to_midpoint"),
    10: (83.024, True, "light_mass_weakest_action_best_visible_available"),
    12: (87.023, True, "light_mass_weakest_action_best_visible_available"),
    14: (95.021, True, "light_mass_weakest_action_best_visible_available"),
    16: (96.064, False, "light_mass_weakest_action_but_offscreen"),
    19: (95.000, False, "lightest_mass_weakest_action_but_offscreen"),
}
environments = []
for source in sources:
    row = metadata[source]
    mass_index = int(row["target_mass_index"])
    queries = [
        index for index, candidate in enumerate(metadata)
        if int(candidate["target_mass_index"]) == mass_index and index != source
    ]
    displacement, final_visible, reason = quality[source]
    environments.append({
        "domain": "id",
        "environment_id": f"mass_index_{mass_index}",
        "target_mass_index": mass_index,
        "target_mass_kg": float(row["target_mass_kg"]),
        "support_indices": [source],
        "query_indices": queries,
        "selection": {
            "support_action_id": int(row["action_id"]),
            "support_action_amplitude": float(row["action_amplitude"]),
            "final_displacement_px": displacement,
            "final_endpoint_visible": final_visible,
            "strictly_eligible": final_visible and 25.0 <= displacement <= 60.0,
            "reason": reason,
        },
    })
manifest = {
    "evaluation_id": "linear_theory_distance_grid_id10_k1_oracle_informative_support25_60_uniform_v2",
    "protocol": "K=1 GT-selected informative support; learned inference-time Z is frozen and reused for all eight disjoint same-mass query actions",
    "support_size": 1,
    "selection_uses_ground_truth": True,
    "selection_target": {
        "metric": "red target-object centroid displacement between initial and final visible endpoints",
        "minimum_displacement_px": 25.0,
        "maximum_displacement_px": 60.0,
        "target_midpoint_px": 42.5,
        "require_visible_final_endpoint": True,
    },
    "environments": environments,
}
Path("$PROTOCOL_DIR/support_query_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
Path("$OUT_DIR/protocol.json").write_text(json.dumps({
    "checkpoint": "$CKPT",
    "context_table": "$TABLE",
    "support_query_manifest": "$PROTOCOL_DIR/support_query_manifest.json",
    "stage2_initial_context": "training_table_mean",
    "stage2_schedule": "3.0:10,1.5:10,0.5:10,0.15:10",
    "stage2_context_dtype": "fp32",
}, indent=2) + "\n")
PY

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  fi
) 9>"$MODEL_LOCK"

.venv/bin/python scripts/infer.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" --output_path "$STAGE1_RAW" \
  --sample_indices "$SOURCES" --num_inference_steps 25 --cfg_scale 1 \
  --fps 20 --quality 6 --seed 20260719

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
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260719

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
  --title "Mass collision C32: informative K=1 supports and inference-time trajectories"

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$OUT_DIR/context_trajectory.jsonl" --source_indices "$SOURCES" \
  --targets_per_source 8 --parameter_label mass_kg \
  --raw_output_path "$TRANSFER_ROOT/raw" --grid_output_path "$TRANSFER_ROOT/grids" \
  --plan_output_path "$TRANSFER_ROOT/transfer_plan.json" \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260719

find "$SUPPORT_COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/support_videos.txt"
find "$TRANSFER_ROOT/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_grid_videos.txt"
find "$TRANSFER_ROOT/raw" -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_raw_videos.txt"
echo "[summary] supports=$(wc -l < "$OUT_DIR/support_videos.txt") grids=$(wc -l < "$OUT_DIR/transfer_grid_videos.txt") transfers=$(wc -l < "$OUT_DIR/transfer_raw_videos.txt") output=$OUT_DIR"

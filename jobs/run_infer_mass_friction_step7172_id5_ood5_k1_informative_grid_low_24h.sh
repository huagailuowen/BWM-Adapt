#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=massfric-5x5-info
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

CONFIG=configs/train/train_mass_friction100_joint_full61_curriculum_c32_old_random_4gpu_4env6action_add12_newlr009_stage1_9300.yaml
CKPT=outputs/checkpoint_backups/mass_friction100_resume91267_step7172_20260722/step-7172.safetensors
TABLE=outputs/checkpoint_backups/mass_friction100_resume91267_step7172_20260722/step-7172.context_table.json
META=data/mass_friction_joint100_bwm_full61_20260718/train.jsonl
ENV_TABLE=data/mass_friction_joint100_bwm_full61_20260718/environment_table.json
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass-fric/libero_two_box_mass_friction_balanced100env_9action_900eps_lerobot_2026-07-18_hai-machine

ACTIVE_IDS=0,9,18,27,36,45,54,63,72,81,90,99,49,41,58,32,67,23,76,14,85,5,94,51,47,43,56,39,60,34,65,30,69,25,74,21,78,16,83,12,87,7,92,3,96,50,48,52,46,53,44,55,42,57,40,59,38,61,37,62,35,64,33,66,31,68,29,70,28,71,26,73,24,75,22,77,20,79,19,80,17,82,15,84

# GT-selected supports, all strictly inside the 25-60 px visible displacement band.
# ID environments span (mass_index, friction_index): (0,0), (2,6), (4,12),
# (10,14), (14,19). OOD environments span: (1,1), (6,6), (10,10),
# (6,11), (13,14).
ID_SOURCES=386,349,242,436,426
OOD_SOURCES=642,37,802,95,739
ALL_SOURCES=${ID_SOURCES},${OOD_SOURCES}

RESULT_ROOT=results/mass_friction/joint100_grid_id5_ood5_k1_oracle_informative_support25_60_v1
PROTOCOL_DIR=${RESULT_ROOT}/protocol
OUT_DIR=${RESULT_ROOT}/methods/ours/step_7172/seed_20260720
STAGE1_RAW=${OUT_DIR}/stage1_raw
STAGE2_RAW=${OUT_DIR}/stage2_raw
ID_COMPARE=${OUT_DIR}/id_support_gt_stage1_stage2
OOD_COMPARE=${OUT_DIR}/ood_support_gt_stage2
ID_TRANSFER=${OUT_DIR}/id_same_environment_other_actions
OOD_TRANSFER=${OUT_DIR}/ood_same_environment_other_actions
LOCAL_ROOT=/tmp/${USER}/massfric_5x5_info_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
mkdir -p "$PROTOCOL_DIR" "$STAGE1_RAW" "$STAGE2_RAW" "$ID_COMPARE" "$OOD_COMPARE" \
  "$ID_TRANSFER/raw" "$ID_TRANSFER/grids" "$OOD_TRANSFER/raw" "$OOD_TRANSFER/grids" \
  "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

LOCAL_CKPT=${LOCAL_ROOT}/step-7172.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-7172.context_table.json
LOCAL_ACTIVE_TABLE=${LOCAL_ROOT}/step-7172.active84.context_table.json
rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

.venv/bin/python - <<PY
import json
from pathlib import Path

active = {int(value) for value in "$ACTIVE_IDS".split(",")}
table = json.loads(Path("$LOCAL_TABLE").read_text())
table["records"] = [
    record for record in table["records"]
    if int(round(float(record["friction_mu"]))) in active
]
Path("$LOCAL_ACTIVE_TABLE").write_text(json.dumps(table, indent=2) + "\n")

metadata = [json.loads(line) for line in Path("$META").read_text().splitlines() if line.strip()]
domains = {
    **{int(value): "id" for value in "$ID_SOURCES".split(",")},
    **{int(value): "ood" for value in "$OOD_SOURCES".split(",")},
}
displacements = {
    386: 34.000, 349: 42.012, 242: 33.015, 436: 42.012, 426: 48.010,
    642: 47.011, 37: 37.014, 802: 41.003, 95: 37.014, 739: 41.012,
}
environments = []
for source, domain in domains.items():
    row = metadata[source]
    env = int(row["environment_group_id"])
    queries = [
        index for index, candidate in enumerate(metadata)
        if int(candidate["environment_group_id"]) == env and index != source
    ]
    environments.append({
        "domain": domain,
        "environment_id": f"env_{env:03d}",
        "environment_group_id": env,
        "mass_index": int(row["mass_index"]),
        "friction_index": int(row["friction_index"]),
        "target_mass_kg": float(row["target_mass_kg"]),
        "target_table_friction_mu": float(row["target_table_friction_mu"]),
        "support_indices": [source],
        "query_indices": queries,
        "selection": {
            "support_action_id": int(row["action_id"]),
            "support_action_amplitude": float(row["action_amplitude"]),
            "final_displacement_px": displacements[source],
            "final_endpoint_visible": True,
            "strictly_eligible": True,
            "reason": "within_target_band_closest_to_midpoint",
        },
    })
manifest = {
    "evaluation_id": "joint100_grid_id5_ood5_k1_oracle_informative_support25_60_v1",
    "protocol": "K=1 GT-selected informative support; learned inference-time Z is frozen and reused for all eight disjoint same-environment query actions",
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
    "active_environment_count": len(active),
    "support_query_manifest": "$PROTOCOL_DIR/support_query_manifest.json",
    "stage2_initial_context": "active84_table_mean",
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
  --sample_indices "$ID_SOURCES" --num_inference_steps 25 --cfg_scale 1 \
  --fps 20 --quality 6 --seed 20260720

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" --support_metadata_path "$META" \
  --ttt_support_same_as_query --ttt_adapt_scope context --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_ACTIVE_TABLE" --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/internal_full_table_context_trajectory.svg" \
  --sample_indices "$ALL_SOURCES" --output_path "$STAGE2_RAW" \
  --comparison_output_path "$OUT_DIR/internal_comparisons_unused" \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260720

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage1_oracle_joint_Z=$STAGE1_RAW" --pred "Stage2_active_mean_TTT=$STAGE2_RAW" \
  --output-dir "$ID_COMPARE" --indices "$ID_SOURCES" \
  --width 224 --height 224 --fps 20 --quality 6

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage2_active_mean_TTT=$STAGE2_RAW" --output-dir "$OOD_COMPARE" \
  --indices "$OOD_SOURCES" --width 224 --height 224 --fps 20 --quality 6

.venv/bin/python scripts/analyze_joint_context_trajectory_pca.py \
  --table-path "$LOCAL_TABLE" --trajectory-path "$OUT_DIR/context_trajectory.jsonl" \
  --environment-table-path "$ENV_TABLE" --active-environment-ids "$ACTIVE_IDS" \
  --id-indices "$ID_SOURCES" --ood-indices "$OOD_SOURCES" \
  --output-svg "$OUT_DIR/active84_joint_context_stage2_trajectory.svg" \
  --output-csv "$OUT_DIR/joint_context_direction_summary.csv" \
  --title "Mass-friction C32: informative K=1 ID/OOD supports and inference-time trajectories"

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$OUT_DIR/context_trajectory.jsonl" --source_indices "$ID_SOURCES" \
  --targets_per_source 8 --parameter_label env_id \
  --condition_fields target_mass_kg,target_table_friction_mu \
  --raw_output_path "$ID_TRANSFER/raw" --grid_output_path "$ID_TRANSFER/grids" \
  --plan_output_path "$ID_TRANSFER/transfer_plan.json" \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260720

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$OUT_DIR/context_trajectory.jsonl" --source_indices "$OOD_SOURCES" \
  --targets_per_source 8 --parameter_label env_id \
  --condition_fields target_mass_kg,target_table_friction_mu \
  --raw_output_path "$OOD_TRANSFER/raw" --grid_output_path "$OOD_TRANSFER/grids" \
  --plan_output_path "$OOD_TRANSFER/transfer_plan.json" \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260720

find "$ID_COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/id_support_videos.txt"
find "$OOD_COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/ood_support_videos.txt"
find "$ID_TRANSFER/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/id_grid_videos.txt"
find "$OOD_TRANSFER/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/ood_grid_videos.txt"
echo "[summary] id_supports=$(wc -l < "$OUT_DIR/id_support_videos.txt") ood_supports=$(wc -l < "$OUT_DIR/ood_support_videos.txt") id_grids=$(wc -l < "$OUT_DIR/id_grid_videos.txt") ood_grids=$(wc -l < "$OUT_DIR/ood_grid_videos.txt") output=$OUT_DIR"

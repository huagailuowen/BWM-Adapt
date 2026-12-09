#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=mf7172-roi10
#SBATCH -p yejin-lo
#SBATCH --constraint=hopper
#SBATCH --gres=gpu:1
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
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch

CONFIG=configs/train/train_mass_friction100_joint_full61_curriculum_c32_old_random_4gpu_4env6action_add12_newlr009_stage1_9300.yaml
EVAL_CONFIG=configs/evaluation/action_tasks/mass_friction_ours_step7172_roi10x_91479.yaml
CKPT=outputs/checkpoint_backups/mass_friction100_resume91267_step7172_20260722/step-7172.safetensors
TABLE=outputs/checkpoint_backups/mass_friction100_resume91267_step7172_20260722/step-7172.context_table.json
META=data/mass_friction_joint100_bwm_full61_20260718/train.jsonl
ENV_TABLE=data/mass_friction_joint100_bwm_full61_20260718/environment_table.json
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass-fric/libero_two_box_mass_friction_balanced100env_9action_900eps_lerobot_2026-07-18_hai-machine
ORIGINAL=outputs/infer_mass_friction100_backup_step7172_stage1_stage2_id3_ood3_91479
STAGE1_RAW=$ORIGINAL/stage1_raw
ROOT=results/mass_friction/joint100_same_environment_actions_91479/methods/ours_stage2_roi10x
TRANSFER=$ROOT/same_environment_other_actions

ACTIVE_IDS=0,9,18,27,36,45,54,63,72,81,90,99,49,41,58,32,67,23,76,14,85,5,94,51,47,43,56,39,60,34,65,30,69,25,74,21,78,16,83,12,87,7,92,3,96,50,48,52,46,53,44,55,42,57,40,59,38,61,37,62,35,64,33,66,31,68,29,70,28,71,26,73,24,75,22,77,20,79,19,80,17,82,15,84
STANDARD_SOURCES=220,634,382,157,499,661,679,229,859,832
ID_SOURCES=220,634,382
OOD_SOURCES=643,94,814
ALL_SOURCES=$STANDARD_SOURCES,$OOD_SOURCES
TARGETS='220:216,217,218,219,221,222,223,224;634:630,631,632,633,635,636,637,638;382:378,379,380,381,383,384,385,386;643:639,640,641,642,644,645,646,647;94:90,91,92,93,95,96,97,98;814:810,811,812,813,815,816,817,818'

for required in "$CKPT" "$TABLE" "$META" "$ENV_TABLE" \
  "$ORIGINAL/id3_same_environment_other_actions/transfer_plan.json" \
  "$ORIGINAL/ood3_same_environment_other_actions/transfer_plan.json"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 1; }
done
for source in $(printf '%s' "$STANDARD_SOURCES" | tr ',' ' '); do
  stage1_video=$(find "$STAGE1_RAW" -maxdepth 1 -type f \
    -name "$(printf 'sample%04d_*' "$source").mp4" -print -quit)
  test -n "$stage1_video" || { echo "[fatal] missing reusable stage1 source=$source" >&2; exit 1; }
done

CACHE=/tmp/$USER/bwm_shared_cache
MODEL=$CACHE/Wan2.2-TI2V-5B
LOCAL_CKPT=$CACHE/trained_ckpts/mass-friction-ours-step-7172.safetensors
LOCAL_TABLE=$CACHE/trained_ckpts/mass-friction-ours-step-7172.context_table.json
LOCAL_ACTIVE_TABLE=$CACHE/trained_ckpts/mass-friction-ours-step-7172.active84.context_table.json
CKPT_LOCK=$CACHE/trained_ckpts/mass-friction-ours-step-7172.lock
mkdir -p "$CACHE" "$CACHE/trained_ckpts" "$ROOT/stage2_raw" \
  "$ROOT/standard10_gt_stage1_stage2" "$ROOT/ood3_gt_stage2" \
  "$TRANSFER/raw" "$TRANSFER/grids_support_plus_queries"
(
  flock 9
  if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then
    mkdir -p "$MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"
    touch "$MODEL/.copy_complete"
  fi
) 9>"$CACHE/Wan2.2-TI2V-5B.lock"
(
  flock 8
  if [[ ! -f "${LOCAL_CKPT}.copy_complete" || ! -s "$LOCAL_CKPT" || ! -s "$LOCAL_TABLE" ]]; then
    echo "[stage] populate original step7172 cache $LOCAL_CKPT"
    rsync -a "$CKPT" "$LOCAL_CKPT"
    rsync -a "$TABLE" "$LOCAL_TABLE"
    touch "${LOCAL_CKPT}.copy_complete"
  else
    echo "[stage] reuse original step7172 cache $LOCAL_CKPT"
  fi
  .venv/bin/python - <<PY
import json
from pathlib import Path
active = {int(value) for value in "$ACTIVE_IDS".split(",")}
data = json.loads(Path("$LOCAL_TABLE").read_text())
data["records"] = [
    record for record in data["records"]
    if int(round(float(record["friction_mu"]))) in active
]
Path("$LOCAL_ACTIVE_TABLE").write_text(json.dumps(data, indent=2) + "\n")
PY
) 8>"$CKPT_LOCK"

echo "[run] original Ours step7172 with Stage2 ROI10x sources=$ALL_SOURCES"
.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" --model_paths "$MODEL" --ckpt_path "$LOCAL_CKPT" \
  --dataset_metadata_path "$META" --dataset_base_path "$BASE" \
  --stage2_ckpt_path "$LOCAL_CKPT" --support_metadata_path "$META" \
  --ttt_support_same_as_query --ttt_adapt_scope context --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_ACTIVE_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$ROOT/context_trajectory.jsonl" \
  --resume_context_trajectory --skip_existing \
  --sample_indices "$ALL_SOURCES" --output_path "$ROOT/stage2_raw" \
  --comparison_output_path "$ROOT/internal_comparisons_unused" \
  --ttt_transfer_targets_by_source "$TARGETS" \
  --ttt_transfer_output_path "$TRANSFER/raw" \
  --ttt_transfer_plan_output_path "$TRANSFER/transfer_plan.json" \
  --ttt_transfer_skip_existing \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
  --spatial_loss_mode fixed_polygon \
  --spatial_loss_roi_weight 10.0 \
  --spatial_loss_roi_view_indices 0 \
  --spatial_loss_roi_source_width 224 \
  --spatial_loss_roi_source_height 224 \
  --spatial_loss_roi_polygon "94,92;142,92;154,224;78,224" \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260720

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage1_oracle_joint_Z=$STAGE1_RAW" --pred "Stage2_TTT_ROI10x=$ROOT/stage2_raw" \
  --output-dir "$ROOT/standard10_gt_stage1_stage2" --indices "$STANDARD_SOURCES" \
  --width 224 --height 224 --fps 20 --quality 6
.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage2_TTT_ROI10x=$ROOT/stage2_raw" \
  --output-dir "$ROOT/ood3_gt_stage2" --indices "$OOD_SOURCES" \
  --width 224 --height 224 --fps 20 --quality 6

cp "$ORIGINAL/id3_same_environment_other_actions/transfer_plan.json" "$TRANSFER/transfer_plan_id.json"
cp "$ORIGINAL/ood3_same_environment_other_actions/transfer_plan.json" "$TRANSFER/transfer_plan_ood.json"

.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path "$META" --dataset-root "$BASE" \
  --transfer-plan "$TRANSFER/transfer_plan.json" --prediction-root "$TRANSFER/raw" \
  --output-dir "$TRANSFER/grids_support_plus_queries" \
  --width 224 --height 224 --fps 20 --quality 6 \
  --columns 5 --support-size 1 --prediction-label "Ours step7172 Stage2 ROI10x"

.venv/bin/python scripts/analyze_joint_context_trajectory_pca.py \
  --table-path "$LOCAL_TABLE" --trajectory-path "$ROOT/context_trajectory.jsonl" \
  --environment-table-path "$ENV_TABLE" --active-environment-ids "$ACTIVE_IDS" \
  --id-indices "$STANDARD_SOURCES" --ood-indices "$OOD_SOURCES" \
  --output-svg "$ROOT/active84_joint_context_stage2_roi10x_trajectory.svg" \
  --output-csv "$ROOT/joint_context_direction_summary.csv" \
  --title "Mass-friction C32 step 7172: Stage2 ROI10x trajectories"

.venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py --config "$EVAL_CONFIG"
.venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
  --config "$EVAL_CONFIG" --lpips --lpips-net alex --lpips-device cuda

cat > "$ROOT/stage2_protocol.json" <<EOF
{
  "method": "ours_stage2_roi10x",
  "checkpoint": "$CKPT",
  "context_table": "$TABLE",
  "environment_protocol": "91479_id3_ood3_k1_eight_queries_per_environment",
  "stage2_initial_context": "active84_table_mean",
  "inner_steps": 40,
  "inner_lr_schedule": "3.0:10,1.5:10,0.5:10,0.15:10",
  "support_loss_spatial_mode": "fixed_polygon",
  "roi_weight": 10.0,
  "roi_view_indices": [0],
  "roi_polygon_224": "94,92;142,92;154,224;78,224"
}
EOF
touch "$ROOT/complete"
echo "[done] mass-friction original Ours step7172 Stage2 ROI10x=$ROOT"

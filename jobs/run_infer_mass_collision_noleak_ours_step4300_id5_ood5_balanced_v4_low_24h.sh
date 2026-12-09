#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=massnl-ours-v4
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
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch

CONFIG=configs/train/train_mass20of30_collision_noleak_mainview_full61_curriculum_c32_old_random_stage1_4300.yaml
STAGE2_VARIANT="${STAGE2_VARIANT:-uniform}"
case "$STAGE2_VARIANT" in
  uniform)
    EVAL_CONFIG=configs/evaluation/action_tasks/mass_collision_noleak_ours_step4300_id5_ood5_balanced_v4.yaml
    METHOD_NAME=ours
    SPATIAL_ARGS=()
    ;;
  roi10x)
    EVAL_CONFIG=configs/evaluation/action_tasks/mass_collision_noleak_ours_step4300_id5_ood5_balanced_roi10x_v4.yaml
    METHOD_NAME=ours_stage2_roi10x
    SPATIAL_ARGS=(
      --spatial_loss_mode fixed_polygon
      --spatial_loss_roi_weight 10.0
      --spatial_loss_roi_view_indices 0
      --spatial_loss_roi_source_width 224
      --spatial_loss_roi_source_height 224
      --spatial_loss_roi_polygon "94,92;142,92;154,224;78,224"
    )
    ;;
  *)
    echo "[fatal] unsupported STAGE2_VARIANT=$STAGE2_VARIANT" >&2
    exit 2
    ;;
esac

CKPT=outputs/mass20of30_collision_noleak_mainview_c32_oldrandom_s1_107470/step-4300.safetensors
TABLE=outputs/mass20of30_collision_noleak_mainview_c32_oldrandom_s1_107470/step-4300.context_table.json
META=data/mass_collision_noleak_all30_mainview_bwm_full61_20260828/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass/libero_two_box_collision_9speed_30mass_linear_theory_distance_noleak_270eps_lerobot_2026-08-27_hai-machine
PROTOCOL=results/mass_collision/noleak_grid_id5_ood5_k1_balanced_visible_or_min_action_v4/protocol
ROOT=results/mass_collision/noleak_grid_id5_ood5_k1_balanced_visible_or_min_action_v4/methods/$METHOD_NAME/step_4300/seed_20260827
TRANSFER=$ROOT/same_mass_other_actions

for required in \
  "$CKPT" "$TABLE" "$META" \
  "$PROTOCOL/support_query_manifest.json" \
  "$PROTOCOL/source_indices.txt" "$PROTOCOL/source_indices_id.txt" \
  "$PROTOCOL/target_indices_by_source.txt" \
  "$PROTOCOL/transfer_plan_id.json" "$PROTOCOL/transfer_plan_ood.json"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 1; }
done
SOURCES=$(cat "$PROTOCOL/source_indices.txt")
ID_SOURCES=$(cat "$PROTOCOL/source_indices_id.txt")
TARGETS=$(cat "$PROTOCOL/target_indices_by_source.txt")

CACHE=/tmp/$USER/bwm_shared_cache
MODEL=$CACHE/Wan2.2-TI2V-5B
LOCAL_CKPT=$CACHE/trained_ckpts/mass-collision-noleak-ours-step-4300.safetensors
LOCAL_TABLE=$CACHE/trained_ckpts/mass-collision-noleak-ours-step-4300.context_table.json
CKPT_LOCK=$CACHE/trained_ckpts/mass-collision-noleak-ours-step-4300.lock
mkdir -p "$CACHE" "$CACHE/trained_ckpts" "$ROOT/stage1_raw" "$ROOT/stage2_raw" \
  "$ROOT/support_gt_stage1_stage2_id" "$TRANSFER/raw" "$TRANSFER/grids_support_plus_queries"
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
    echo "[stage] populate shared checkpoint cache $LOCAL_CKPT"
    rsync -a "$CKPT" "$LOCAL_CKPT"
    rsync -a "$TABLE" "$LOCAL_TABLE"
    touch "${LOCAL_CKPT}.copy_complete"
  else
    echo "[stage] reuse shared checkpoint cache $LOCAL_CKPT"
  fi
) 8>"$CKPT_LOCK"

ID_SOURCE_LIST=$(printf '%s' "$ID_SOURCES" | tr ',' ' ')
MISSING_ID_SOURCES=()
for source in $ID_SOURCE_LIST; do
  stage1_video=$(find "$ROOT/stage1_raw" -maxdepth 1 -type f \
    -name "$(printf 'sample%04d_*' "$source").mp4" -print -quit)
  if [[ -n "$stage1_video" ]]; then
    echo "[resume] stage1 source=$source already complete: $stage1_video"
    continue
  fi
  MISSING_ID_SOURCES+=("$source")
done
if (( ${#MISSING_ID_SOURCES[@]} > 0 )); then
  STAGE1_INDICES=$(IFS=,; echo "${MISSING_ID_SOURCES[*]}")
  echo "[run] stage1 sources=$STAGE1_INDICES (one persistent model load)"
  .venv/bin/python scripts/infer.py \
    --config "$CONFIG" --model_paths "$MODEL" --ckpt_path "$LOCAL_CKPT" \
    --dataset_metadata_path "$META" --dataset_base_path "$BASE" \
    --physical_context_table_path "$LOCAL_TABLE" \
    --output_path "$ROOT/stage1_raw" --sample_indices "$STAGE1_INDICES" --skip_existing \
    --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260827
else
  echo "[resume] all stage1 sources complete; no stage1 model load"
fi

echo "[run] stage2+transfer sources=$SOURCES variant=$STAGE2_VARIANT (one persistent model load)"
.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" --model_paths "$MODEL" --ckpt_path "$LOCAL_CKPT" \
  --dataset_metadata_path "$META" --dataset_base_path "$BASE" \
  --stage2_ckpt_path "$LOCAL_CKPT" --support_metadata_path "$META" \
  --ttt_support_same_as_query --ttt_adapt_scope context --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$ROOT/context_trajectory.jsonl" \
  --resume_context_trajectory --skip_existing \
  --sample_indices "$SOURCES" --output_path "$ROOT/stage2_raw" \
  --comparison_output_path "$ROOT/internal_comparisons_unused" \
  --ttt_transfer_targets_by_source "$TARGETS" \
  --ttt_transfer_output_path "$TRANSFER/raw" \
  --ttt_transfer_plan_output_path "$TRANSFER/transfer_plan.json" \
  --ttt_transfer_skip_existing \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
  "${SPATIAL_ARGS[@]}" \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260827

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage1_oracle_mass_Z=$ROOT/stage1_raw" --pred "Stage2_TTT=$ROOT/stage2_raw" \
  --output-dir "$ROOT/support_gt_stage1_stage2_id" --indices "$ID_SOURCES" \
  --width 224 --height 224 --fps 20 --quality 6

cp "$PROTOCOL/transfer_plan_id.json" "$TRANSFER/transfer_plan_id.json"
cp "$PROTOCOL/transfer_plan_ood.json" "$TRANSFER/transfer_plan_ood.json"

.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path "$META" --dataset-root "$BASE" --transfer-plan "$TRANSFER/transfer_plan.json" \
  --prediction-root "$TRANSFER/raw" --output-dir "$TRANSFER/grids_support_plus_queries" \
  --width 224 --height 224 --fps 20 --quality 6

.venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py --config "$EVAL_CONFIG"
.venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
  --config "$EVAL_CONFIG" --lpips --lpips-net alex --lpips-device cuda

cat > "$ROOT/stage2_protocol.json" <<EOF
{
  "variant": "$STAGE2_VARIANT",
  "environment_protocol": "balanced_5id_5ood_k1",
  "very_light_mass_threshold_kg": 0.1,
  "very_light_environment_count": 2
}
EOF
echo "[done] variant=$STAGE2_VARIANT ours=$ROOT"

#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pnp-j2g-xfer
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=360G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

TRAIN_JOB=108628
STEP=5300
TRAIN_ROOT=outputs/pnp_second_joint_gain20_mainview_c32_oldrandom_roi6x_initial4_add4_stage1_6500_${TRAIN_JOB}
CKPT=$TRAIN_ROOT/step-$STEP.safetensors
TABLE=$TRAIN_ROOT/step-$STEP.context_table.json
CONFIG=configs/train/train_pnp_second_joint_gain20_position3_jointabs_stride3_mainview_c32_oldrandom_roi6x_initial4_add4_stage1_6500.yaml
SOURCE_META=data/pnp_second_joint_gain20_position3_jointabs_121raw_stride3_phase1_mainview_20260829/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pnp_various_machine_dynamics/libero_second_joint_gain_source_state_action_bank_20machine_3position_10source_600eps_lerobot_2026-08-29_hai-machine
RESULT_ROOT=results/pnp_machine_dynamics/joint2_gain20_id5_k1_support9query_mainview_roi6_step5300_v1
META=$RESULT_ROOT/protocol/frozen_eval_metadata.jsonl
SELECTION=$RESULT_ROOT/protocol/selection.tsv
OURS_ROOT=$RESULT_ROOT/methods/ours/step_5300/seed_20260901
STAGE1_ROOT=$OURS_ROOT/stage1
STAGE2_ROOT=$OURS_ROOT/stage2
COMPARISON_ROOT=$RESULT_ROOT/comparisons
LOCAL_ROOT=/tmp/$USER/pnp_joint2_gain_id5_xfer_$SLURM_JOB_ID
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/step-$STEP.safetensors
LOCAL_TABLE=$LOCAL_ROOT/step-$STEP.context_table.json
SEED=20260901
FPS=7
ACTIVE=$(seq -s, 0 19)

for required in "$CKPT" "$TABLE" "$CONFIG" "$SOURCE_META" "$META" "$SELECTION"; do
  [[ -s "$required" ]] || { echo "Missing inference input: $required" >&2; exit 3; }
done

mkdir -p "$LOCAL_ROOT" "$SHARED_ROOT" "$STAGE1_ROOT/predictions" \
  "$STAGE2_ROOT/support_predictions" "$STAGE2_ROOT/query_predictions" \
  "$STAGE2_ROOT/predictions" "$STAGE2_ROOT/trajectories" \
  "$COMPARISON_ROOT/individual" "$COMPARISON_ROOT/videos" \
  "$COMPARISON_ROOT/plots" logs/slurm
trap 'find "$LOCAL_ROOT" -depth -delete 2>/dev/null || true' EXIT

rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"
(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" ]]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$SHARED_ROOT/Wan2.2-TI2V-5B.lock"

cat > "$STAGE1_ROOT/run_manifest.json" <<EOF
{"method":"ours","evaluation_mode":"stage1_training_time","checkpoint":"$CKPT","context_table":"$TABLE","seed":$SEED,"context":"training-time environment-specific Z","views":["observation.images.image"]}
EOF
cat > "$STAGE2_ROOT/run_manifest.json" <<EOF
{"method":"ours","evaluation_mode":"stage2_inference_time","checkpoint":"$CKPT","initial_context":"mean of all 20 training-time Z","support_count_per_environment":1,"query_count_per_environment":9,"inner_schedule":"3.0:10,1.5:10,0.5:10,0.15:10","context_dtype":"fp32","adapt_scope":"Z only","roi_weight":6,"seed":$SEED}
EOF

run_shard() {
  local shard=$1
  local first_group=$2
  local last_group=$3
  local gpu=$4
  local all_indices support_indices mapping trajectory shard_root support_output
  shard_root=$STAGE2_ROOT/shard$shard
  trajectory=$STAGE2_ROOT/trajectories/shard$shard.jsonl
  support_output=$STAGE2_ROOT/support_predictions/shard$shard/raw
  mkdir -p "$shard_root/internal_comparisons" "$shard_root/internal_grids" "$support_output"
  all_indices=$(awk -F '\t' -v lo="$first_group" -v hi="$last_group" 'NR>1 && $1>=lo && $1<=hi {v=v (v?",":"") $6} END{print v}' "$SELECTION")
  support_indices=$(awk -F '\t' -v lo="$first_group" -v hi="$last_group" 'NR>1 && $1>=lo && $1<=hi && $4=="support" {v=v (v?",":"") $6} END{print v}' "$SELECTION")
  mapping=$(awk -F '\t' -v lo="$first_group" -v hi="$last_group" '
    NR>1 && $1>=lo && $1<=hi && $4=="support" {source[$1]=$6}
    NR>1 && $1>=lo && $1<=hi && $4=="query" {targets[$1]=targets[$1] (targets[$1]?",":"") $6}
    END {for(g=lo;g<=hi;g++) out=out (out?";":"") source[g] ":" targets[g]; print out}
  ' "$SELECTION")
  [[ -n "$all_indices" && -n "$support_indices" && -n "$mapping" ]] || return 4
  echo "[shard_start] shard=$shard gpu=$gpu all=$all_indices supports=$support_indices mapping=$mapping"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer.py \
    --config "$CONFIG" \
    --dataset_base_path "$BASE" \
    --dataset_metadata_path "$META" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --physical_context_table_path "$LOCAL_TABLE" \
    --output_path "$STAGE1_ROOT/predictions" \
    --sample_indices "$all_indices" \
    --num_inference_steps 25 \
    --cfg_scale 1 --fps "$FPS" --quality 6 --seed "$SEED"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$CONFIG" \
    --dataset_base_path "$BASE" \
    --dataset_metadata_path "$META" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --stage2_ckpt_path "$LOCAL_CKPT" \
    --support_metadata_path "$META" \
    --ttt_support_same_as_query \
    --ttt_adapt_scope context \
    --ttt_context_fp32 \
    --ttt_initial_context_table_path "$LOCAL_TABLE" \
    --ttt_context_table_path "$LOCAL_TABLE" \
    --ttt_context_active_values "$ACTIVE" \
    --ttt_context_trajectory_path "$trajectory" \
    --sample_indices "$support_indices" \
    --output_path "$support_output" \
    --comparison_output_path "$shard_root/internal_comparisons" \
    --stage2_inner_steps 40 \
    --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
    --stage2_inner_grad_clip 1.0 \
    --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min -1.0 \
    --stage2_context_clamp_max 1.0 \
    --spatial_loss_mode fixed_polygon \
    --spatial_loss_roi_weight 6.0 \
    --spatial_loss_roi_view_indices "0" \
    --spatial_loss_roi_source_width 224 \
    --spatial_loss_roi_source_height 224 \
    --spatial_loss_roi_polygon "63,18;161,18;156,126;131,182;67,182;46,126" \
    --num_inference_steps 25 \
    --cfg_scale 1 --fps "$FPS" --quality 6 --seed "$SEED"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer_context_transfer_grid.py \
    --config "$CONFIG" \
    --dataset_base_path "$BASE" \
    --dataset_metadata_path "$META" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --trajectory_path "$trajectory" \
    --source_indices "$support_indices" \
    --target_indices_by_source "$mapping" \
    --targets_per_source 9 \
    --raw_output_path "$STAGE2_ROOT/query_predictions" \
    --grid_output_path "$shard_root/internal_grids" \
    --plan_output_path "$shard_root/transfer_plan.json" \
    --skip_grid \
    --parameter_label joint2_gain \
    --num_inference_steps 25 \
    --cfg_scale 1 --fps "$FPS" --quality 6 --seed "$SEED"
  echo "[shard_done] shard=$shard"
}

run_shard 0 0 2 0 > "$STAGE2_ROOT/shard0.worker.log" 2>&1 &
pid0=$!
run_shard 1 3 4 1 > "$STAGE2_ROOT/shard1.worker.log" 2>&1 &
pid1=$!
status=0
wait "$pid0" || status=$?
wait "$pid1" || status=$?
[[ "$status" -eq 0 ]] || { echo "Inference shard failed status=$status" >&2; exit "$status"; }

while IFS= read -r video; do
  ln -sfn "$(realpath "$video")" "$STAGE2_ROOT/predictions/$(basename "$video")"
done < <(find "$STAGE2_ROOT/support_predictions" "$STAGE2_ROOT/query_predictions" -type f -name '*.mp4' | sort)
cat "$STAGE2_ROOT/trajectories/shard0.jsonl" "$STAGE2_ROOT/trajectories/shard1.jsonl" > "$STAGE2_ROOT/trajectories/all_supports.jsonl"

for group in $(seq 0 4); do
  indices=$(awk -F '\t' -v group="$group" 'NR>1 && $1==group {v=v (v?",":"") $6} END{print v}' "$SELECTION")
  machine=$(awk -F '\t' -v group="$group" 'NR>1 && $1==group {print $2; exit}' "$SELECTION")
  gain=$(awk -F '\t' -v group="$group" 'NR>1 && $1==group {print $3; exit}' "$SELECTION")
  comparison_dir=$COMPARISON_ROOT/individual/env$(printf '%02d' "$machine")
  mkdir -p "$comparison_dir"
  .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --pred "Ours_training_time_Z=$STAGE1_ROOT/predictions" \
    --pred "Ours_inference_time_Z=$STAGE2_ROOT/predictions" \
    --output-dir "$comparison_dir" \
    --indices "$indices" \
    --width 224 --height 224 --fps "$FPS" --quality 6 \
    --gt-resize-mode letterbox \
    --output-suffix "_gt_stage1_stage2_support_transfer"

  grid_manifest=$COMPARISON_ROOT/logs/env$(printf '%02d' "$machine")_grid_inputs.tsv
  : > "$grid_manifest"
  input_index=0
  while IFS=$'\t' read -r role query_order sample_index position action kind; do
    prefix=$(printf 'sample%04d_' "$sample_index")
    comparison=$(find "$comparison_dir" -maxdepth 1 -name "$prefix*.mp4" -print -quit)
    [[ -n "$comparison" ]] || { echo "Missing comparison group=$group sample=$sample_index" >&2; exit 5; }
    if [[ "$role" == support ]]; then
      label="SUPPORT | p$position a$action $kind"
    else
      label="QUERY $((query_order + 1)) | p$position a$action $kind"
    fi
    printf '%s\t%s\n' "$comparison" "$label" >> "$grid_manifest"
    input_index=$((input_index + 1))
  done < <(awk -F '\t' -v group="$group" 'NR>1 && $1==group {print $4 "\t" $5 "\t" $6 "\t" $8 "\t" $9 "\t" $10}' "$SELECTION")
  [[ "$input_index" -eq 10 ]] || { echo "Expected support plus nine queries for group=$group" >&2; exit 6; }
  .venv/bin/python scripts/compose_labeled_video_columns.py \
    --manifest "$grid_manifest" \
    --output "$COMPARISON_ROOT/videos/env$(printf '%02d' "$machine")_gain${gain}_support1_query9_gt_ours_training_inference_grid.mp4" \
    --fps "$FPS" --quality 6
done

find "$COMPARISON_ROOT/videos" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$COMPARISON_ROOT/grid_videos.txt"
echo "[summary] grids=$(wc -l < "$COMPARISON_ROOT/grid_videos.txt") result=$RESULT_ROOT"

#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pnp-j2g-k8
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
SOURCE_BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pnp_various_machine_dynamics/libero_second_joint_gain_source_state_action_bank_20machine_3position_10source_600eps_lerobot_2026-08-29_hai-machine
RESULT_ROOT=results/pnp_machine_dynamics/joint2_gain20_id5_k8sameep_4stage4general_query9_mainview_roi6_step5300_v2
META=$RESULT_ROOT/protocol/frozen_eval_metadata.jsonl
SELECTION=$RESULT_ROOT/protocol/selection.tsv
OURS_ROOT=$RESULT_ROOT/methods/ours/step_5300/seed_20260902
STAGE1_ROOT=$OURS_ROOT/stage1
STAGE2_ROOT=$OURS_ROOT/stage2
COMPARISON_ROOT=$RESULT_ROOT/comparisons
LOCAL_ROOT=/tmp/$USER/pnp_joint2_gain_id5_k8_$SLURM_JOB_ID
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_DATA=$SHARED_ROOT/pnp_second_joint_gain_20260829
LOCAL_CKPT=$LOCAL_ROOT/step-$STEP.safetensors
LOCAL_TABLE=$LOCAL_ROOT/step-$STEP.context_table.json
SEED=20260902
FPS=7
ACTIVE=$(seq -s, 0 19)

for required in "$CKPT" "$TABLE" "$CONFIG" "$META" "$SELECTION"; do
  [[ -s "$required" ]] || { echo "Missing inference input: $required" >&2; exit 3; }
done

mkdir -p "$LOCAL_ROOT" "$SHARED_ROOT" "$STAGE1_ROOT/predictions" \
  "$STAGE2_ROOT/anchor_predictions" "$STAGE2_ROOT/support_predictions" \
  "$STAGE2_ROOT/query_predictions" "$STAGE2_ROOT/predictions" \
  "$STAGE2_ROOT/trajectories" "$COMPARISON_ROOT/individual" \
  "$COMPARISON_ROOT/videos" "$COMPARISON_ROOT/plots" "$COMPARISON_ROOT/logs" logs/slurm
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
(
  flock 8
  if [[ ! -f "$LOCAL_DATA/.copy_complete" ]]; then
    mkdir -p "$LOCAL_DATA"
    rsync -a "$SOURCE_BASE/" "$LOCAL_DATA/"
    touch "$LOCAL_DATA/.copy_complete"
  fi
) 8>"$SHARED_ROOT/pnp_second_joint_gain_20260829.lock"

cat > "$OURS_ROOT/run_manifest.json" <<EOF
{"method":"ours","checkpoint":"$CKPT","context_table":"$TABLE","seed":$SEED,"support":"one episode, four stage-aware plus four general chunks","stage2_support_gradient":"mean over eight chunks","queries_per_environment":9,"views":["observation.images.image"]}
EOF

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

run_shard() {
  local shard=$1
  local first_group=$2
  local last_group=$3
  local gpu=$4
  local all_indices anchors mapping trajectory shard_root anchor_output support_output
  shard_root=$STAGE2_ROOT/shard$shard
  trajectory=$STAGE2_ROOT/trajectories/shard$shard.jsonl
  anchor_output=$STAGE2_ROOT/anchor_predictions/shard$shard/raw
  support_output=$STAGE2_ROOT/support_predictions/shard$shard/raw
  mkdir -p "$shard_root/internal_comparisons" "$shard_root/internal_grids" \
    "$anchor_output" "$support_output"
  all_indices=$(awk -F '\t' -v lo="$first_group" -v hi="$last_group" 'NR>1 && $1>=lo && $1<=hi {v=v (v?",":"") $6} END{print v}' "$SELECTION")
  anchors=$(awk -F '\t' -v lo="$first_group" -v hi="$last_group" 'NR>1 && $1>=lo && $1<=hi && $4=="support" && $5==0 {v=v (v?",":"") $6} END{print v}' "$SELECTION")
  mapping=$(awk -F '\t' -v lo="$first_group" -v hi="$last_group" '
    NR>1 && $1>=lo && $1<=hi && $4=="support" && $5==0 {source[$1]=$6}
    NR>1 && $1>=lo && $1<=hi && $4=="query" {targets[$1]=targets[$1] (targets[$1]?",":"") $6}
    END {for(g=lo;g<=hi;g++) out=out (out?";":"") source[g] ":" targets[g]; print out}
  ' "$SELECTION")
  [[ -n "$all_indices" && -n "$anchors" && -n "$mapping" ]] || return 4
  echo "[shard_start] shard=$shard gpu=$gpu rows=$all_indices anchors=$anchors"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer.py \
    --config "$CONFIG" --dataset_base_path "$LOCAL_DATA" \
    --dataset_metadata_path "$META" --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" --physical_context_table_path "$LOCAL_TABLE" \
    --output_path "$STAGE1_ROOT/predictions" --sample_indices "$all_indices" \
    --num_inference_steps 25 --cfg_scale 1 --fps "$FPS" --quality 6 --seed "$SEED"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$CONFIG" --dataset_base_path "$LOCAL_DATA" \
    --dataset_metadata_path "$META" --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" --stage2_ckpt_path "$LOCAL_CKPT" \
    --support_metadata_path "$META" --ttt_support_same_episode \
    --ttt_support_gradient_accumulation --ttt_adapt_scope context \
    --ttt_context_fp32 --ttt_initial_context_table_path "$LOCAL_TABLE" \
    --ttt_context_table_path "$LOCAL_TABLE" --ttt_context_active_values "$ACTIVE" \
    --ttt_context_trajectory_path "$trajectory" \
    --ttt_context_pca_output_path "$STAGE2_ROOT/trajectories/shard$shard.internal.svg" \
    --sample_indices "$anchors" --output_path "$anchor_output" \
    --comparison_output_path "$shard_root/internal_comparisons" \
    --render_support --support_output_path "$support_output" \
    --support_comparison_output_path "$shard_root/support_comparisons" \
    --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
    --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min -1.0 --stage2_context_clamp_max 1.0 \
    --spatial_loss_mode fixed_polygon --spatial_loss_roi_weight 6.0 \
    --spatial_loss_roi_view_indices "0" --spatial_loss_roi_source_width 224 \
    --spatial_loss_roi_source_height 224 \
    --spatial_loss_roi_polygon "63,18;161,18;156,126;131,182;67,182;46,126" \
    --num_inference_steps 25 --cfg_scale 1 --fps "$FPS" --quality 6 --seed "$SEED"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer_context_transfer_grid.py \
    --config "$CONFIG" --dataset_base_path "$LOCAL_DATA" \
    --dataset_metadata_path "$META" --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" --trajectory_path "$trajectory" \
    --source_indices "$anchors" --target_indices_by_source "$mapping" \
    --targets_per_source 9 --raw_output_path "$STAGE2_ROOT/query_predictions" \
    --grid_output_path "$shard_root/internal_grids" \
    --plan_output_path "$shard_root/transfer_plan.json" --skip_grid \
    --parameter_label joint2_gain --num_inference_steps 25 \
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
anchors=$(awk -F '\t' 'NR>1 && $4=="support" && $5==0 {v=v (v?",":"") $6} END{print v}' "$SELECTION")
.venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
  --table-path "$LOCAL_TABLE" --trajectory-path "$STAGE2_ROOT/trajectories/all_supports.jsonl" \
  --active-frictions "$ACTIVE" --id-indices "$anchors" --ood-indices "" \
  --output-svg "$COMPARISON_ROOT/plots/joint2_gain_id5_k8_training_time_and_inference_time_Z.svg" \
  --output-csv "$COMPARISON_ROOT/plots/joint2_gain_id5_k8_training_time_and_inference_time_Z.csv" \
  --parameter-label machine_index \
  --title "PnP joint-2 gain: same-episode eight-support adaptation"

compose_group() {
  local group=$1
  local role=$2
  local machine gain indices comparison_dir manifest output count
  machine=$(awk -F '\t' -v group="$group" 'NR>1 && $1==group {print $2; exit}' "$SELECTION")
  gain=$(awk -F '\t' -v group="$group" 'NR>1 && $1==group {print $3; exit}' "$SELECTION")
  indices=$(awk -F '\t' -v group="$group" -v role="$role" 'NR>1 && $1==group && $4==role {v=v (v?",":"") $6} END{print v}' "$SELECTION")
  comparison_dir=$COMPARISON_ROOT/individual/env$(printf '%02d' "$machine")/$role
  mkdir -p "$comparison_dir"
  .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
    --metadata-path "$META" --dataset-base-path "$LOCAL_DATA" \
    --pred "Ours_training_time_Z=$STAGE1_ROOT/predictions" \
    --pred "Ours_inference_time_Z=$STAGE2_ROOT/predictions" \
    --output-dir "$comparison_dir" --indices "$indices" \
    --width 224 --height 224 --fps "$FPS" --quality 6 --gt-resize-mode letterbox \
    --output-suffix "_gt_ours_training_time_ours_inference_time" \
    > "$COMPARISON_ROOT/logs/env$(printf '%02d' "$machine")_${role}.log" 2>&1
  manifest=$COMPARISON_ROOT/logs/env$(printf '%02d' "$machine")_${role}_grid_inputs.tsv
  : > "$manifest"
  count=0
  while IFS=$'\t' read -r order sample_index position action kind phase; do
    prefix=$(printf 'sample%04d_' "$sample_index")
    comparison=$(find "$comparison_dir" -maxdepth 1 -name "$prefix*.mp4" -print -quit)
    [[ -n "$comparison" ]] || { echo "Missing comparison sample=$sample_index" >&2; return 5; }
    if [[ "$role" == support ]]; then
      [[ "$kind" == stage ]] && label="SUPPORT $((order + 1)) | stage phase$phase" || label="SUPPORT $((order + 1)) | general"
    else
      label="QUERY $((order + 1)) | p$position a$action $kind"
    fi
    printf '%s\t%s\n' "$comparison" "$label" >> "$manifest"
    count=$((count + 1))
  done < <(awk -F '\t' -v group="$group" -v role="$role" 'NR>1 && $1==group && $4==role {print $5 "\t" $6 "\t" $8 "\t" $9 "\t" $10 "\t" $11}' "$SELECTION")
  output=$COMPARISON_ROOT/videos/env$(printf '%02d' "$machine")_gain${gain}_${role}_gt_ours_training_inference_grid.mp4
  .venv/bin/python scripts/compose_labeled_video_columns.py \
    --manifest "$manifest" --output "$output" --fps "$FPS" --quality 6
  echo "[grid] role=$role columns=$count output=$output"
}

for group in $(seq 0 4); do
  compose_group "$group" support
  compose_group "$group" query
done
find "$COMPARISON_ROOT/videos" -maxdepth 1 -type f -name '*.mp4' -printf '%p\n' | sort > "$COMPARISON_ROOT/grid_videos.txt"
echo "[summary] grids=$(wc -l < "$COMPARISON_ROOT/grid_videos.txt") result=$RESULT_ROOT"

#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ball-sameframe
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=250G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

TRAINING_JOB=101378
MODEL_STEP=5500
CONTEXT_STEP=5500
TRAIN_ROOT=outputs/real_ball_friction_align_medium_7env_60f_1view_c32_random_oldmethod_roi6x_4gpu_3env6skill_stage1_5500_${TRAINING_JOB}
CKPT=${TRAIN_ROOT}/step-${MODEL_STEP}.safetensors
TABLE=${TRAIN_ROOT}/step-${CONTEXT_STEP}.context_table.json
CONFIG=configs/train/train_real_ball_friction_align_medium_7env_60f_curriculum_c32_random_oldmethod_roi6x_4gpu_3env6skill_stage1_5500.yaml
SOURCE_META=data/real_ball_friction_align_medium_7env_60f_1prefix9impact_1view_20260818/train.jsonl
SOURCE_DATA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/ball_friction_8_17_align_medium

OUT_DIR=outputs/infer_real_ball_friction_sameframe_integergear_roi6x_${TRAINING_JOB}_m${MODEL_STEP}_c${CONTEXT_STEP}_${SLURM_JOB_ID}
QUERY_META=${OUT_DIR}/sameframe_integergear_query_metadata.jsonl
SUPPORT_META=${OUT_DIR}/one_level6_support_per_ball.jsonl
SELECTION=${OUT_DIR}/selection.tsv
GRID_DIR=${OUT_DIR}/ball_grids
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
LOCAL_DATA=${SHARED_ROOT}/datasets_real/ball_friction_align_medium_7env_1view_20260818
LOCAL_ARTIFACTS=${SHARED_ROOT}/artifacts/ball_friction_roi6x_101378_step5500
LOCAL_CKPT=${LOCAL_ARTIFACTS}/step-5500.safetensors
LOCAL_TABLE=${LOCAL_ARTIFACTS}/step-5500.context_table.json
SYNTHETIC_ROOT=${LOCAL_DATA}/_counterfactual_sameframe_integergear_roi6x
SEED=20260828
FPS=20

for required in "$CKPT" "$TABLE" "$CONFIG" "$SOURCE_META"; do
  [[ -s "$required" ]] || { echo "Missing inference input: $required" >&2; exit 3; }
done
mkdir -p "$OUT_DIR" "$GRID_DIR" "$SHARED_ROOT" "$LOCAL_ARTIFACTS" logs/slurm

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
  mkdir -p "$LOCAL_DATA"
  rsync -a --delete "$SOURCE_DATA/" "$LOCAL_DATA/"
) 8>"$SHARED_ROOT/real_ball_friction_align_medium_7env_1view_20260818.lock"

(
  flock 7
  [[ -s "$LOCAL_CKPT" ]] || cp "$CKPT" "$LOCAL_CKPT"
  [[ -s "$LOCAL_TABLE" ]] || cp "$TABLE" "$LOCAL_TABLE"
) 7>"$LOCAL_ARTIFACTS/copy.lock"

rm -rf "$SYNTHETIC_ROOT"
.venv/bin/python scripts/build_ball_friction_same_frame_integer_gear_eval.py \
  --source-metadata "$SOURCE_META" \
  --dataset-root "$LOCAL_DATA" \
  --synthetic-root "$SYNTHETIC_ROOT" \
  --query-metadata "$QUERY_META" \
  --support-metadata "$SUPPORT_META" \
  --selection-tsv "$SELECTION" \
  --audit-csv "$OUT_DIR/action_edit_audit.csv" \
  --audit-plot "$OUT_DIR/action_edit_audit.svg" \
  --manifest "$OUT_DIR/action_edit_manifest.json" \
  --support-gear 6 \
  --fps "$FPS" \
  --minimum-post-frames 4

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
experiment=same visual initial frame, same Level-6 source trajectory, integer Level 1-10 action time-warps
support=one real Level-6 impact chunk per ball
latent=adapt once from support with ROI6x, then freeze and reuse for all 10 actions
visual_condition=all 10 queries for one ball use the exact same support video and start frame
source_GT=the same Level-6 support reference repeated in all columns; it is not target-gear GT
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
stage2_spatial_loss=fixed polygon normalized ROI weight 6x
stage2_roi_polygon=100,218;640,175;640,302;100,335 on 640x480
EOF

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

run_shard() {
  local shard=$1
  local first_group=$2
  local last_group=$3
  local shard_out=${OUT_DIR}/shard${shard}
  local stage1_raw=${shard_out}/stage1_raw
  local stage2_raw=${shard_out}/stage2_raw
  local comparisons=${shard_out}/comparisons
  local indices
  indices=$(awk -F '\t' -v lo="$first_group" -v hi="$last_group" '
    NR > 1 && $2 >= lo && $2 <= hi { values = values (values ? "," : "") $1 }
    END { print values }
  ' "$SELECTION")
  mkdir -p "$stage1_raw" "$stage2_raw" "$comparisons"

  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/infer.py \
    --config "$CONFIG" --dataset_base_path "$LOCAL_DATA" --dataset_metadata_path "$QUERY_META" \
    --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
    --physical_context_table_path "$LOCAL_TABLE" --output_path "$stage1_raw" \
    --sample_indices "$indices" --skip_existing --num_inference_steps 25 \
    --cfg_scale 1 --fps "$FPS" --quality 6 --seed "$SEED"

  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$CONFIG" --dataset_base_path "$LOCAL_DATA" --dataset_metadata_path "$QUERY_META" \
    --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" --stage2_ckpt_path "$LOCAL_CKPT" \
    --support_metadata_path "$SUPPORT_META" --stage2_group_keys "environment_index" \
    --ttt_adapt_scope context --ttt_context_fp32 \
    --ttt_initial_context_table_path "$LOCAL_TABLE" --ttt_context_table_path "$LOCAL_TABLE" \
    --ttt_context_active_values "0,1,2,3,4,5,6" \
    --ttt_context_trajectory_path "${shard_out}/context_trajectory.jsonl" \
    --ttt_context_pca_output_path "${shard_out}/context_trajectory_internal.svg" \
    --sample_indices "$indices" --skip_existing --resume_context_trajectory \
    --output_path "$stage2_raw" --comparison_output_path "${shard_out}/internal_comparisons_unused" \
    --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
    --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min -1.0 --stage2_context_clamp_max 1.0 \
    --spatial_loss_mode fixed_polygon --spatial_loss_roi_weight 6.0 \
    --spatial_loss_roi_source_width 640 --spatial_loss_roi_source_height 480 \
    --spatial_loss_roi_polygon "100,218;640,175;640,302;100,335" \
    --num_inference_steps 25 --cfg_scale 1 --fps "$FPS" --quality 6 --seed "$SEED"

  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
    --metadata-path "$QUERY_META" --dataset-base-path "$LOCAL_DATA" \
    --pred "Stage1_training_time_Z=$stage1_raw" --pred "Stage2_shared_support_Z=$stage2_raw" \
    --output-dir "$comparisons" --indices "$indices" --width 224 --height 224 \
    --fps "$FPS" --quality 6 --gt-resize-mode letterbox \
    --output-suffix "_sameframe_sourceGT_stage1_stage2_integergear"
}

status=0
for shard_spec in "0 0 1" "1 2 3" "2 4 5" "3 6 6"; do
  read -r shard first_group last_group <<< "$shard_spec"
  run_shard "$shard" "$first_group" "$last_group" \
    > "$OUT_DIR/shard${shard}.worker.log" 2>&1 || status=$?
  [[ "$status" -eq 0 ]] || break
done
[[ "$status" -eq 0 ]] || exit "$status"

cat "$OUT_DIR"/shard*/context_trajectory.jsonl > "$OUT_DIR/context_trajectory_all_balls.jsonl"
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
for group in $(seq 0 6); do
  shard=$((group / 2))
  shard_compare=${OUT_DIR}/shard${shard}/comparisons
  ball_id=$(awk -F '\t' -v group="$group" 'NR > 1 && $2 == group { print $3; exit }' "$SELECTION")
  ffmpeg_args=(-hide_banner -loglevel error -y)
  filter=""
  stack=""
  input_index=0
  while IFS=$'\t' read -r query_index target_gear; do
    sample_prefix=$(printf 'sample%04d_' "$query_index")
    comparison=$(find "$shard_compare" -maxdepth 1 -name "${sample_prefix}*.mp4" -print -quit)
    [[ -n "$comparison" ]] || exit 5
    ffmpeg_args+=(-i "$comparison")
    filter+="[${input_index}:v]drawtext=fontfile=${FONT}:text='Ball ${ball_id} | same frame | target L${target_gear}':x=5:y=5:fontsize=15:fontcolor=white:box=1:boxcolor=black@0.78[v${input_index}];"
    stack+="[v${input_index}]"
    input_index=$((input_index + 1))
  done < <(awk -F '\t' -v group="$group" 'NR > 1 && $2 == group { print $1 "\t" $4 }' "$SELECTION")
  [[ "$input_index" -eq 10 ]] || exit 6
  filter+="${stack}hstack=inputs=10[v]"
  ffmpeg "${ffmpeg_args[@]}" -filter_complex "$filter" -map '[v]' -an \
    -c:v libx264 -crf 20 -pix_fmt yuv420p -movflags +faststart -shortest \
    "$GRID_DIR/ball${ball_id}_sameframe_10integergears_sourceGT_stage1_stage2_roi6x.mp4"
done

find "$OUT_DIR" -path '*/comparisons/*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
find "$GRID_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"

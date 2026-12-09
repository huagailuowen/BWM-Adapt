#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ball-half-roi6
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

OUT_DIR=outputs/infer_real_ball_friction_halfgear_roi6x_${TRAINING_JOB}_m${MODEL_STEP}_c${CONTEXT_STEP}_${SLURM_JOB_ID}
QUERY_META=${OUT_DIR}/half_gear_query_metadata.jsonl
SUPPORT_META=${OUT_DIR}/one_gt_support_per_ball.jsonl
SELECTION=${OUT_DIR}/selection.tsv
AUDIT_CSV=${OUT_DIR}/action_edit_audit.csv
AUDIT_PLOT=${OUT_DIR}/action_edit_audit.svg
EDIT_MANIFEST=${OUT_DIR}/action_edit_manifest.json
GRID_DIR=${OUT_DIR}/ball_grids

SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
LOCAL_DATA=${SHARED_ROOT}/datasets_real/ball_friction_align_medium_7env_1view_20260818
LOCAL_ARTIFACTS=${SHARED_ROOT}/artifacts/ball_friction_roi6x_101378_step5500
LOCAL_CKPT=${LOCAL_ARTIFACTS}/step-5500.safetensors
LOCAL_TABLE=${LOCAL_ARTIFACTS}/step-5500.context_table.json
SYNTHETIC_ROOT=${LOCAL_DATA}/_counterfactual_halfgear_roi6x
SEED=20260825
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
.venv/bin/python scripts/build_ball_friction_half_gear_eval.py \
  --source-metadata "$SOURCE_META" \
  --dataset-root "$LOCAL_DATA" \
  --synthetic-root "$SYNTHETIC_ROOT" \
  --query-metadata "$QUERY_META" \
  --support-metadata "$SUPPORT_META" \
  --selection-tsv "$SELECTION" \
  --audit-csv "$AUDIT_CSV" \
  --audit-plot "$AUDIT_PLOT" \
  --manifest "$EDIT_MANIFEST" \
  --support-gear 6 \
  --fps "$FPS" \
  --seed "$SEED"

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=$TRAINING_JOB
model_checkpoint=$CKPT
context_table=$TABLE
action_edit=same recorded geometric path, continuously time-warped during rightward swing
action_and_state_edit=same temporal phase map
target_gears=1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5,9.5
support=one real gear-6 impact GT chunk per ball
latent_reuse=adapt once per ball, then reuse the same learned Z for all 9 half-gear queries
query_first_frame=the unedited source GT frame at query start
source_GT_role=lower integer-gear reference; no counterfactual real GT exists
stage2_adapt_scope=context only, fp32
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_regularization=0.001
stage2_context_clamp=-1,1
stage2_spatial_loss=fixed polygon ROI, normalized, weight 6x
stage2_roi_polygon=100,218;640,175;640,302;100,335 on 640x480 source frames
generation_steps=25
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
  local shard_out=${OUT_DIR}/shard${shard}
  local stage1_raw=${shard_out}/stage1_raw
  local stage2_raw=${shard_out}/stage2_raw
  local comparisons=${shard_out}/comparisons
  local indices
  indices=$(awk -F '\t' -v lo="$first_group" -v hi="$last_group" '
    NR > 1 && $2 >= lo && $2 <= hi { values = values (values ? "," : "") $1 }
    END { print values }
  ' "$SELECTION")
  [[ -n "$indices" ]] || { echo "No query indices for shard $shard" >&2; return 4; }
  mkdir -p "$stage1_raw" "$stage2_raw" "$comparisons"
  echo "[shard_start] shard=$shard gpu=$gpu groups=$first_group-$last_group indices=$indices"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer.py \
    --config "$CONFIG" \
    --dataset_base_path "$LOCAL_DATA" \
    --dataset_metadata_path "$QUERY_META" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --physical_context_table_path "$LOCAL_TABLE" \
    --output_path "$stage1_raw" \
    --sample_indices "$indices" \
    --skip_existing \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps "$FPS" \
    --quality 6 \
    --seed "$SEED"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$CONFIG" \
    --dataset_base_path "$LOCAL_DATA" \
    --dataset_metadata_path "$QUERY_META" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --stage2_ckpt_path "$LOCAL_CKPT" \
    --support_metadata_path "$SUPPORT_META" \
    --stage2_group_keys "environment_index" \
    --ttt_adapt_scope context \
    --ttt_context_fp32 \
    --ttt_initial_context_table_path "$LOCAL_TABLE" \
    --ttt_context_table_path "$LOCAL_TABLE" \
    --ttt_context_active_values "0,1,2,3,4,5,6" \
    --ttt_context_trajectory_path "${shard_out}/context_trajectory.jsonl" \
    --ttt_context_pca_output_path "${shard_out}/context_trajectory_internal.svg" \
    --sample_indices "$indices" \
    --skip_existing \
    --resume_context_trajectory \
    --output_path "$stage2_raw" \
    --comparison_output_path "${shard_out}/internal_comparisons_unused" \
    --stage2_inner_steps 40 \
    --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
    --stage2_inner_grad_clip 1.0 \
    --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min -1.0 \
    --stage2_context_clamp_max 1.0 \
    --spatial_loss_mode fixed_polygon \
    --spatial_loss_roi_weight 6.0 \
    --spatial_loss_roi_source_width 640 \
    --spatial_loss_roi_source_height 480 \
    --spatial_loss_roi_polygon "100,218;640,175;640,302;100,335" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps "$FPS" \
    --quality 6 \
    --seed "$SEED"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
    --metadata-path "$QUERY_META" \
    --dataset-base-path "$LOCAL_DATA" \
    --pred "Stage1_training_time_Z=$stage1_raw" \
    --pred "Stage2_inference_time_Z=$stage2_raw" \
    --output-dir "$comparisons" \
    --indices "$indices" \
    --width 224 \
    --height 224 \
    --fps "$FPS" \
    --quality 6 \
    --gt-resize-mode letterbox \
    --output-suffix "_sourceGT_stage1_stage2_halfgear"
  echo "[shard_done] shard=$shard comparisons=$(find "$comparisons" -maxdepth 1 -name '*.mp4' | wc -l)"
}

status=0
for shard_spec in "0 0 1" "1 2 3" "2 4 5" "3 6 6"; do
  read -r shard first_group last_group <<< "$shard_spec"
  run_shard "$shard" "$first_group" "$last_group" 0 \
    > "$OUT_DIR/shard${shard}.worker.log" 2>&1 || status=$?
  [[ "$status" -eq 0 ]] || break
done
if [[ "$status" -ne 0 ]]; then
  echo "At least one inference shard failed with status=$status" >&2
  exit "$status"
fi

cat "$OUT_DIR"/shard*/context_trajectory.jsonl > "$OUT_DIR/context_trajectory_all_balls.jsonl"
find "$OUT_DIR" -path '*/comparisons/*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"

FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
for group in $(seq 0 6); do
  shard=$((group / 2))
  shard_compare=${OUT_DIR}/shard${shard}/comparisons
  ball_id=$(awk -F '\t' -v group="$group" 'NR > 1 && $2 == group { print $3; exit }' "$SELECTION")
  ffmpeg_args=(-hide_banner -loglevel error -y)
  filter=""
  stack=""
  input_index=0
  while IFS=$'\t' read -r query_index source_gear target_gear; do
    sample_prefix=$(printf 'sample%04d_' "$query_index")
    comparison=$(find "$shard_compare" -maxdepth 1 -name "${sample_prefix}*.mp4" -print -quit)
    [[ -n "$comparison" ]] || { echo "Missing comparison group=$group target=$target_gear index=$query_index" >&2; exit 5; }
    ffmpeg_args+=(-i "$comparison")
    filter+="[${input_index}:v]drawtext=fontfile=${FONT}:text='Ball ${ball_id} | source L${source_gear} GT | edited L${target_gear}':x=5:y=5:fontsize=15:fontcolor=white:box=1:boxcolor=black@0.78[v${input_index}];"
    stack+="[v${input_index}]"
    input_index=$((input_index + 1))
  done < <(awk -F '\t' -v group="$group" 'NR > 1 && $2 == group { print $1 "\t" $4 "\t" $5 }' "$SELECTION")
  [[ "$input_index" -eq 9 ]] || { echo "Expected 9 half-gears for group=$group, got $input_index" >&2; exit 6; }
  filter+="${stack}hstack=inputs=9[v]"
  ffmpeg "${ffmpeg_args[@]}" \
    -filter_complex "$filter" -map '[v]' -an -c:v libx264 -crf 20 \
    -pix_fmt yuv420p -movflags +faststart -shortest \
    "$GRID_DIR/ball${ball_id}_9halfgears_sourceGT_stage1_stage2_roi6x.mp4"
done

find "$GRID_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"

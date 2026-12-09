#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=stickhold-xfer
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=360G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

SOURCE_INFER_JOB=${1:?Pass the primary inference Slurm job ID}
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

TRAINING_JOB=108512
STEP=5500
TRAIN_ROOT=outputs/real_stick_balance_8env_120raw_stride3_80lift_episode90train10test_c32_random_stable_4gpu_3env6action_stage1_5500_108512
SOURCE_ROOT=outputs/infer_real_stick_balance_holdout_${TRAINING_JOB}_step${STEP}_train4_test3_stage1_stage2_$SOURCE_INFER_JOB
CONFIG=configs/train/train_real_stick_balance_8env_120raw_stride3_80lift_episode90train10test_c32_random_stable_4gpu_3env6action_stage1_5500.yaml
CKPT=$TRAIN_ROOT/step-$STEP.safetensors
META=$SOURCE_ROOT/eval_metadata.jsonl
SELECTION=$SOURCE_ROOT/selection.tsv
SOURCE_DATA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/stick_balance

OUT_DIR=outputs/infer_real_stick_balance_holdout_${TRAINING_JOB}_supportz_train4_test3_from${SOURCE_INFER_JOB}_$SLURM_JOB_ID
GRID_DIR=$OUT_DIR/environment_transfer_grids
LOCAL_ROOT=/tmp/$USER/stick_balance_holdout_transfer_$SLURM_JOB_ID
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_DATA=$SHARED_ROOT/datasets_real/stick_balance_20260810
LOCAL_CKPT=$LOCAL_ROOT/step-$STEP.safetensors
FPS=7
SEED=20260831

for required in "$CONFIG" "$CKPT" "$META" "$SELECTION" "$SOURCE_ROOT/shard0/context_trajectory.jsonl" "$SOURCE_ROOT/shard1/context_trajectory.jsonl"; do
  [[ -s "$required" ]] || { echo "Missing transfer input: $required" >&2; exit 3; }
done

mkdir -p "$OUT_DIR" "$GRID_DIR" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm
trap 'find "$LOCAL_ROOT" -depth -delete 2>/dev/null || true' EXIT
rsync -a "$CKPT" "$LOCAL_CKPT"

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
  rsync -a --delete --exclude='*Old*' "$SOURCE_DATA/" "$LOCAL_DATA/"
) 8>"$SHARED_ROOT/real_stick_balance_20260810.lock"

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=$TRAINING_JOB
source_inference_job=$SOURCE_INFER_JOB
checkpoint=$CKPT
step=$STEP
protocol=one independent train support learns Z; fixed final Z transfers to 4 train and all 3 held-out test episodes in the same environment
support_is_never_test=true
support_is_not_a_query=true
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
frame_stride=3
model_frames=41
raw_span=120
grid_layout=7 columns (4 TRAIN then 3 TEST); rows are GT, Stage1 training-time Z, Stage2 support-learned Z
EOF

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

run_transfer_shard() {
  local shard=$1
  local first_group=$2
  local last_group=$3
  local gpu=$4
  local shard_out=$OUT_DIR/shard$shard
  local sources
  local mapping
  sources=$(awk -F '\t' -v lo="$first_group" -v hi="$last_group" '
    NR > 1 && $1 >= lo && $1 <= hi && $3 == "support" { values = values (values ? "," : "") $5 }
    END { print values }
  ' "$SELECTION")
  mapping=$(awk -F '\t' -v lo="$first_group" -v hi="$last_group" '
    NR > 1 && $1 >= lo && $1 <= hi && $3 == "support" { source[$1] = $5 }
    NR > 1 && $1 >= lo && $1 <= hi && $3 == "query" { targets[$1] = targets[$1] (targets[$1] ? "," : "") $5 }
    END { for (g = lo; g <= hi; g++) out = out (out ? ";" : "") source[g] ":" targets[g]; print out }
  ' "$SELECTION")
  [[ -n "$sources" && -n "$mapping" ]] || { echo "Missing mapping for shard=$shard" >&2; return 4; }
  mkdir -p "$shard_out/raw" "$shard_out/internal_grids" "$shard_out/comparisons"
  echo "[shard_start] shard=$shard gpu=$gpu sources=$sources mapping=$mapping"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer_context_transfer_grid.py \
    --config "$CONFIG" \
    --dataset_base_path "$LOCAL_DATA" \
    --dataset_metadata_path "$META" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --trajectory_path "$SOURCE_ROOT/shard$shard/context_trajectory.jsonl" \
    --source_indices "$sources" \
    --target_indices_by_source "$mapping" \
    --target_selection distinct_episodes \
    --targets_per_source 7 \
    --raw_output_path "$shard_out/raw" \
    --grid_output_path "$shard_out/internal_grids" \
    --plan_output_path "$shard_out/transfer_plan.json" \
    --skip_existing \
    --skip_grid \
    --parameter_label "environment_Z" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps "$FPS" \
    --quality 6 \
    --seed "$SEED"

  for group in $(seq "$first_group" "$last_group"); do
    local source_index
    local target_indices
    local source_raw
    local comparison_dir
    source_index=$(awk -F '\t' -v group="$group" 'NR > 1 && $1 == group && $3 == "support" { print $5; exit }' "$SELECTION")
    target_indices=$(awk -F '\t' -v group="$group" '
      NR > 1 && $1 == group && $3 == "query" { values = values (values ? "," : "") $5 }
      END { print values }
    ' "$SELECTION")
    source_raw=$shard_out/raw/$(printf 'source%04d_mu%.6f' "$source_index" "$group")
    comparison_dir=$shard_out/comparisons/group$group
    mkdir -p "$comparison_dir"

    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
      --metadata-path "$META" \
      --dataset-base-path "$LOCAL_DATA" \
      --pred "Stage1_training_time_Z=$SOURCE_ROOT/shard$shard/stage1_raw" \
      --pred "Stage2_support_learned_Z=$source_raw" \
      --output-dir "$comparison_dir" \
      --indices "$target_indices" \
      --width 224 \
      --height 224 \
      --fps "$FPS" \
      --quality 6 \
      --gt-resize-mode letterbox \
      --output-suffix "_gt_stage1_supportz_stage2"
  done
  echo "[shard_done] shard=$shard"
}

run_transfer_shard 0 0 3 0 > "$OUT_DIR/shard0.worker.log" 2>&1 &
pid0=$!
run_transfer_shard 1 4 7 1 > "$OUT_DIR/shard1.worker.log" 2>&1 &
pid1=$!
status=0
wait "$pid0" || status=$?
wait "$pid1" || status=$?
[[ "$status" -eq 0 ]] || { echo "Transfer shard failed status=$status" >&2; exit "$status"; }

FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
for group in $(seq 0 7); do
  shard=$((group / 4))
  comparison_dir=$OUT_DIR/shard$shard/comparisons/group$group
  environment=$(awk -F '\t' -v group="$group" 'NR > 1 && $1 == group { print $2; exit }' "$SELECTION")
  short_environment=${environment%_lerobot}
  support_episode=$(awk -F '\t' -v group="$group" 'NR > 1 && $1 == group && $3 == "support" { print $6; exit }' "$SELECTION")
  ffmpeg_args=(-hide_banner -loglevel error -y)
  filter=""
  stack=""
  input_index=0
  while IFS=$'\t' read -r split episode sample_index; do
    sample_prefix=$(printf 'sample%04d_' "$sample_index")
    comparison=$(find "$comparison_dir" -maxdepth 1 -name "$sample_prefix*.mp4" -print -quit)
    [[ -n "$comparison" ]] || { echo "Missing transfer comparison group=$group sample=$sample_index" >&2; exit 5; }
    ffmpeg_args+=(-i "$comparison")
    filter="$filter[$input_index:v]drawtext=fontfile=$FONT:text='$split ep $episode | support ep $support_episode':x=6:y=5:fontsize=17:fontcolor=white:box=1:boxcolor=black@0.75[v$input_index];"
    stack="$stack[v$input_index]"
    input_index=$((input_index + 1))
  done < <(awk -F '\t' -v group="$group" 'NR > 1 && $1 == group && $3 == "query" { print toupper($4) "\t" $6 "\t" $5 }' "$SELECTION")
  [[ "$input_index" -eq 7 ]] || { echo "Expected 7 transfer query columns for group=$group" >&2; exit 6; }
  filter="$filter$stack hstack=inputs=7[v]"
  ffmpeg "${ffmpeg_args[@]}" -filter_complex "$filter" -map '[v]' -an \
    -c:v libx264 -crf 20 -pix_fmt yuv420p -movflags +faststart -shortest \
    "$GRID_DIR/${short_environment}_support_ep${support_episode}_to_train4_test3_gt_stage1_stage2_grid.mp4"
done

find "$OUT_DIR" -path '*/raw/*/*.mp4' -printf '%p\n' | sort > "$OUT_DIR/raw_videos.txt"
find "$GRID_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] raw=$(wc -l < "$OUT_DIR/raw_videos.txt") grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"

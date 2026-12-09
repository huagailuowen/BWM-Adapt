#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ballfric-grid-1g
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

TRAINING_JOB=97720
MODEL_STEP=3500
CONTEXT_STEP=3700
TRAIN_ROOT=outputs/real_ball_friction_8env_60f_c32_random_4gpu_3env6skill_stage1_5500_${TRAINING_JOB}
CKPT=${TRAIN_ROOT}/step-${MODEL_STEP}.safetensors
TABLE=${TRAIN_ROOT}/phase-0810-0013-step-003700-all_context-curriculum_phase_end.context_table.json
CONFIG=configs/train/train_real_ball_friction_8env_60f_curriculum_c32_random_4gpu_3env6skill_stage1_5500.yaml
SOURCE_META=data/real_ball_friction_8env_60f_1prefix9impact_20260809/train.jsonl
SOURCE_DATA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/ball_friction

OUT_DIR=outputs/infer_real_ball_friction_${TRAINING_JOB}_m${MODEL_STEP}_c${CONTEXT_STEP}_8ball_6level_grid_resumable
LEGACY_OUT_DIR=outputs/infer_real_ball_friction_${TRAINING_JOB}_m${MODEL_STEP}_c${CONTEXT_STEP}_8ball_6level_grid_98074
EVAL_META=${OUT_DIR}/eval_metadata.jsonl
SELECTION=${OUT_DIR}/selection.tsv
GRID_DIR=${OUT_DIR}/ball_grids
LOCAL_ROOT=/tmp/${USER}/ball_friction_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
LOCAL_DATA=${SHARED_ROOT}/datasets_real/ball_friction_20260809
LOCAL_CKPT=${LOCAL_ROOT}/step-${MODEL_STEP}.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/context-step-${CONTEXT_STEP}.context_table.json
SEED=20260810
FPS=20

for required in "$CKPT" "$TABLE" "$CONFIG" "$SOURCE_META"; do
  [[ -s "$required" ]] || { echo "Missing inference input: $required" >&2; exit 3; }
done

mkdir -p "$OUT_DIR" "$GRID_DIR" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm
if [[ -d "$LEGACY_OUT_DIR" ]]; then
  rsync -a --ignore-existing "$LEGACY_OUT_DIR/" "$OUT_DIR/"
fi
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
  mkdir -p "$LOCAL_DATA"
  rsync -a --delete "$SOURCE_DATA/" "$LOCAL_DATA/"
) 8>"$SHARED_ROOT/real_ball_friction_20260809.lock"

# Add the explicit source-valid frame count needed by the GT renderer. Training
# already used the equivalent valid_physical_frames field and tail-padded loader.
.venv/bin/python - <<PY
import json
import random
from collections import defaultdict
from pathlib import Path

source = Path("$SOURCE_META")
destination = Path("$EVAL_META")
selection_path = Path("$SELECTION")
rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
for row in rows:
    row["valid_frames"] = int(row.get("valid_physical_frames", 60))
destination.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))

cells = defaultdict(list)
for index, row in enumerate(rows):
    if row.get("sampling_kind") == "impact":
        cells[(int(row["environment_index"]), int(row["skill_gear"]))].append(index)

rng = random.Random($SEED)
lines = ["context_group\tenvironment\tskill_level\tsample_index\tepisode\tstart_frame\tend_frame\n"]
for group in range(8):
    available = [level for level in range(1, 11) if cells[(group, level)]]
    if len(available) != 10:
        raise RuntimeError(f"group {group} has levels {available}")
    selected_levels = sorted(rng.sample(available, 6))
    for level in selected_levels:
        sample_index = rng.choice(cells[(group, level)])
        row = rows[sample_index]
        lines.append(
            f"{group}\t{row['environment']}\t{level}\t{sample_index}\t"
            f"{row['source_episode_index']}\t{row['start_frame']}\t{row['end_frame']}\n"
        )
selection_path.write_text("".join(lines))
print(f"[selection] rows={len(lines)-1} metadata={destination} selection={selection_path}")
PY

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=$TRAINING_JOB
model_checkpoint=$CKPT
model_step=$MODEL_STEP
context_table=$TABLE
context_step=$CONTEXT_STEP
environments=ball-0,ball-1,ball-2,ball-3,ball-4,ball-7,ball-9,ball-11
levels_per_environment=6 distinct levels sampled without replacement
query_within_level=random impact Episode/window
selection_seed=$SEED
stage1_context=environment training-time table entry at context step $CONTEXT_STEP
stage2_initial_context=mean of all 8 learned contexts
stage2_support=query chunk itself
stage2_adapt_scope=context only
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
stage2_context_regularization=0.001
stage2_context_clamp=-1,1
physical_chunk_frames=60
model_frames=61 with repeated final frame
comparison_layout=6 action columns; each column stacks GT,Stage1,Stage2 vertically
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
    NR > 1 && $1 >= lo && $1 <= hi { values = values (values ? "," : "") $4 }
    END { print values }
  ' "$SELECTION")
  [[ -n "$indices" ]] || { echo "No indices for shard $shard" >&2; return 4; }
  mkdir -p "$stage1_raw" "$stage2_raw" "$comparisons"
  echo "[shard_start] shard=$shard gpu=$gpu groups=$first_group-$last_group indices=$indices"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer.py \
    --config "$CONFIG" \
    --dataset_base_path "$LOCAL_DATA" \
    --dataset_metadata_path "$EVAL_META" \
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
    --dataset_metadata_path "$EVAL_META" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --stage2_ckpt_path "$LOCAL_CKPT" \
    --support_metadata_path "$EVAL_META" \
    --ttt_support_same_as_query \
    --ttt_adapt_scope context \
    --ttt_context_fp32 \
    --ttt_initial_context_table_path "$LOCAL_TABLE" \
    --ttt_context_table_path "$LOCAL_TABLE" \
    --ttt_context_active_values "0,1,2,3,4,5,6,7" \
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
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps "$FPS" \
    --quality 6 \
    --seed "$SEED"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
    --metadata-path "$EVAL_META" \
    --dataset-base-path "$LOCAL_DATA" \
    --pred "Stage1_training_time_Z=$stage1_raw" \
    --pred "Stage2_inference_time_TTT=$stage2_raw" \
    --output-dir "$comparisons" \
    --indices "$indices" \
    --width 224 \
    --height 224 \
    --fps "$FPS" \
    --quality 6 \
    --gt-resize-mode letterbox \
    --output-suffix "_gt_stage1_stage2"
  echo "[shard_done] shard=$shard comparisons=$(find "$comparisons" -maxdepth 1 -name '*.mp4' | wc -l)"
}

status=0
for shard in 0 1 2 3; do
  first_group=$((shard * 2))
  last_group=$((first_group + 1))
  run_shard "$shard" "$first_group" "$last_group" 0 \
    > "$OUT_DIR/shard${shard}.worker.log" 2>&1 || status=$?
  if [[ "$status" -ne 0 ]]; then
    break
  fi
done
if [[ "$status" -ne 0 ]]; then
  echo "At least one inference shard failed with status=$status" >&2
  exit "$status"
fi

FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
for group in $(seq 0 7); do
  shard=$((group / 2))
  shard_compare=${OUT_DIR}/shard${shard}/comparisons
  environment=$(awk -F '\t' -v group="$group" 'NR > 1 && $1 == group { print $2; exit }' "$SELECTION")
  short_environment=${environment%_lerobot}
  ffmpeg_args=(-hide_banner -loglevel error -y)
  filter=""
  stack=""
  input_index=0
  while IFS=$'\t' read -r level sample_index; do
    sample_prefix=$(printf 'sample%04d_' "$sample_index")
    comparison=$(find "$shard_compare" -maxdepth 1 -name "${sample_prefix}*.mp4" -print -quit)
    [[ -n "$comparison" ]] || { echo "Missing comparison group=$group level=$level index=$sample_index" >&2; exit 5; }
    ffmpeg_args+=(-i "$comparison")
    filter+="[${input_index}:v]drawtext=fontfile=${FONT}:text='${short_environment}  level ${level}':x=w-tw-8:y=5:fontsize=19:fontcolor=white:box=1:boxcolor=black@0.75[v${input_index}];"
    stack+="[v${input_index}]"
    input_index=$((input_index + 1))
  done < <(awk -F '\t' -v group="$group" 'NR > 1 && $1 == group { print $3 "\t" $4 }' "$SELECTION")
  [[ "$input_index" -eq 6 ]] || { echo "Expected 6 columns for group=$group, got $input_index" >&2; exit 6; }
  filter+="${stack}hstack=inputs=6[v]"
  ffmpeg "${ffmpeg_args[@]}" \
    -filter_complex "$filter" -map '[v]' -an -c:v libx264 -crf 20 \
    -pix_fmt yuv420p -movflags +faststart -shortest \
    "$GRID_DIR/${short_environment}_6levels_gt_stage1_stage2_grid.mp4"
done

find "$OUT_DIR" -path '*/comparisons/*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
find "$GRID_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"

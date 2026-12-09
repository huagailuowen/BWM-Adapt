#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=stickbal-eval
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

TRAINING_JOB=98364
STEP=5500
TRAIN_ROOT=outputs/real_stick_balance_8env_120raw_stride3_80lift_c32_random_stable_4gpu_3env6action_stage1_5500_${TRAINING_JOB}
CKPT=${TRAIN_ROOT}/step-${STEP}.safetensors
TABLE=${TRAIN_ROOT}/step-${STEP}.context_table.json
CONFIG=configs/train/train_real_stick_balance_8env_120raw_stride3_80lift_curriculum_c32_random_stable_4gpu_3env6action_stage1_5500.yaml
SOURCE_META=data/real_stick_balance_8env_120raw_stride3_1general4lift_20260810/train.jsonl
SOURCE_DATA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/stick_balance

OUT_DIR=outputs/infer_real_stick_balance_${TRAINING_JOB}_step${STEP}_8env_6ep_gt_stage1_stage2_${SLURM_JOB_ID}
EVAL_META=${OUT_DIR}/eval_metadata.jsonl
SELECTION=${OUT_DIR}/selection.tsv
GRID_DIR=${OUT_DIR}/environment_grids
LOCAL_ROOT=/tmp/${USER}/stick_balance_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
LOCAL_DATA=${SHARED_ROOT}/datasets_real/stick_balance_20260810
LOCAL_CKPT=${LOCAL_ROOT}/step-${STEP}.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-${STEP}.context_table.json
SEED=20260812
FPS=7

for required in "$CKPT" "$TABLE" "$CONFIG" "$SOURCE_META"; do
  [[ -s "$required" ]] || { echo "Missing inference input: $required" >&2; exit 3; }
done

mkdir -p "$OUT_DIR" "$GRID_DIR" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm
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
  rsync -a --delete --exclude='*Old*' "$SOURCE_DATA/" "$LOCAL_DATA/"
) 8>"$SHARED_ROOT/real_stick_balance_20260810.lock"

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
    row["valid_frames"] = int(row.get("valid_sampled_frames", 41))
destination.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))

by_group_episode = defaultdict(lambda: defaultdict(list))
for index, row in enumerate(rows):
    if row.get("sampling_kind") == "lift":
        by_group_episode[int(row["environment_index"])][int(row["source_episode_index"])].append(index)

rng = random.Random($SEED)
lines = ["context_group\tenvironment\tsample_index\tepisode\tstart_frame\tend_frame\n"]
for group in range(8):
    by_episode = by_group_episode[group]
    selected_episodes = sorted(rng.sample(sorted(by_episode), 6))
    for episode in selected_episodes:
        sample_index = rng.choice(by_episode[episode])
        row = rows[sample_index]
        lines.append(
            f"{group}\t{row['environment']}\t{sample_index}\t{episode}\t"
            f"{row['start_frame']}\t{row['end_frame']}\n"
        )
selection_path.write_text("".join(lines))
print(f"[selection] samples={len(lines)-1} metadata={destination}")
PY

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=$TRAINING_JOB
checkpoint=$CKPT
context_table=$TABLE
step=$STEP
environments=8 non-old stick-balance environments
episodes_per_environment=6 sampled uniformly without replacement
chunk_selection=one uniformly selected full-lift candidate within each selected episode
frame_stride=3
model_frames=41
raw_span=120
stage1_context=environment training-time Z table entry
stage2_initial_context=mean of all 8 learned Z entries
stage2_support=query chunk itself
stage2_adapt_scope=context only
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
comparison_layout=6 episode columns; each column stacks GT,Stage1,Stage2 vertically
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
    NR > 1 && $1 >= lo && $1 <= hi { values = values (values ? "," : "") $3 }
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
    --ttt_context_pca_output_path "${shard_out}/context_trajectory.svg" \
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

run_shard 0 0 3 0 > "$OUT_DIR/shard0.worker.log" 2>&1 &
pid0=$!
run_shard 1 4 7 1 > "$OUT_DIR/shard1.worker.log" 2>&1 &
pid1=$!
status=0
wait "$pid0" || status=$?
wait "$pid1" || status=$?
[[ "$status" -eq 0 ]] || { echo "Inference shard failed status=$status" >&2; exit "$status"; }

FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
for group in $(seq 0 7); do
  shard=$((group / 4))
  comparison_dir=${OUT_DIR}/shard${shard}/comparisons
  environment=$(awk -F '\t' -v group="$group" 'NR > 1 && $1 == group { print $2; exit }' "$SELECTION")
  short_environment=${environment%_lerobot}
  ffmpeg_args=(-hide_banner -loglevel error -y)
  filter=""
  stack=""
  input_index=0
  while IFS=$'\t' read -r episode sample_index; do
    sample_prefix=$(printf 'sample%04d_' "$sample_index")
    comparison=$(find "$comparison_dir" -maxdepth 1 -name "${sample_prefix}*.mp4" -print -quit)
    [[ -n "$comparison" ]] || { echo "Missing comparison group=$group episode=$episode" >&2; exit 5; }
    ffmpeg_args+=(-i "$comparison")
    filter+="[${input_index}:v]drawtext=fontfile=${FONT}:text='${short_environment}  episode ${episode}':x=6:y=5:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.75[v${input_index}];"
    stack+="[v${input_index}]"
    input_index=$((input_index + 1))
  done < <(awk -F '\t' -v group="$group" 'NR > 1 && $1 == group { print $4 "\t" $3 }' "$SELECTION")
  [[ "$input_index" -eq 6 ]] || { echo "Expected 6 columns for group=$group" >&2; exit 6; }
  filter+="${stack}hstack=inputs=6[v]"
  ffmpeg "${ffmpeg_args[@]}" -filter_complex "$filter" -map '[v]' -an \
    -c:v libx264 -crf 20 -pix_fmt yuv420p -movflags +faststart -shortest \
    "$GRID_DIR/${short_environment}_6episodes_gt_stage1_stage2_grid.mp4"
done

find "$OUT_DIR" -path '*/comparisons/*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
find "$GRID_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"

#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ball-roll1d-eval
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

TRAINING_JOB=108511
MODEL_STEP=3900
CONTEXT_STEP=4100
TRAIN_ROOT=outputs/real_ball_friction_align_medium_7env_60f_eef_swing_angle_episode90_10_c32_random_oldmethod_roi6x_4gpu_3env6skill_stage1_5500_${TRAINING_JOB}
CKPT=${TRAIN_ROOT}/step-${MODEL_STEP}.safetensors
TABLE=${TRAIN_ROOT}/phase-0831-1028-step-004100-all_context-curriculum_phase_end.context_table.json
CONFIG=configs/train/train_real_ball_friction_align_medium_7env_60f_eef_swing_angle_episode90_10_c32_random_oldmethod_roi6x_4gpu_3env6skill_stage1_5500.yaml
SPLIT_ROOT=data/real_ball_friction_align_medium_7env_60f_eef_state_action_episode90_10_20260828
TRAIN_META=${SPLIT_ROOT}/train.jsonl
TEST_META=${SPLIT_ROOT}/test.jsonl
SOURCE_DATA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/ball_friction_8_17_align_medium

OUT_DIR=outputs/infer_real_ball_friction_roll1d_${TRAINING_JOB}_m${MODEL_STEP}_c${CONTEXT_STEP}_trainid_testheldout_grid_${SLURM_JOB_ID}
EVAL_META=${OUT_DIR}/eval_trainid_testheldout.jsonl
SUPPORT_META=${OUT_DIR}/one_heldout_support_per_ball.jsonl
SELECTION=${OUT_DIR}/selection.tsv
SUPPORT_SELECTION=${OUT_DIR}/support_selection.tsv
GRID_DIR=${OUT_DIR}/ball_grids
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
LOCAL_DATA=${SHARED_ROOT}/datasets_real/ball_friction_align_medium_7env_1view_20260818
LOCAL_ARTIFACTS=${SHARED_ROOT}/artifacts/ball_roll1d_${TRAINING_JOB}_m${MODEL_STEP}_c${CONTEXT_STEP}
LOCAL_CKPT=${LOCAL_ARTIFACTS}/step-${MODEL_STEP}.safetensors
LOCAL_TABLE=${LOCAL_ARTIFACTS}/step-${CONTEXT_STEP}.context_table.json
SEED=20260829
FPS=20
FFMPEG_BIN=$(command -v ffmpeg || .venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')

for required in "$CKPT" "$TABLE" "$CONFIG" "$TRAIN_META" "$TEST_META"; do
  [[ -s "$required" ]] || { echo "Missing inference input: $required" >&2; exit 3; }
done

mkdir -p "$OUT_DIR/input_manifest" "$GRID_DIR" "$SHARED_ROOT" logs/slurm
cp "${SPLIT_ROOT}/manifest_summary.json" \
   "${SPLIT_ROOT}/episode_split.jsonl" \
   "/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/configs/train/action_stats/real_ball_friction_align_medium_train_eef_swing_angle_stats.json" \
   "$OUT_DIR/input_manifest/"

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
  if [[ ! -f "$LOCAL_ARTIFACTS/.copy_complete" ]]; then
    mkdir -p "$LOCAL_ARTIFACTS"
    rsync -a "$CKPT" "$LOCAL_CKPT"
    rsync -a "$TABLE" "$LOCAL_TABLE"
    touch "$LOCAL_ARTIFACTS/.copy_complete"
  fi
) 7>"$SHARED_ROOT/ball_roll1d_${TRAINING_JOB}_m${MODEL_STEP}_c${CONTEXT_STEP}.lock"

.venv/bin/python - <<PY
import json
import random
from collections import defaultdict
from pathlib import Path

train_rows = [json.loads(line) for line in Path("$TRAIN_META").read_text().splitlines() if line.strip()]
test_rows = [json.loads(line) for line in Path("$TEST_META").read_text().splitlines() if line.strip()]
rng = random.Random($SEED)

def impact_rows(rows, group, excluded_episode=None):
    result = []
    for row in rows:
        if int(row["environment_index"]) != group or row.get("sampling_kind") != "impact":
            continue
        if excluded_episode is not None and int(row["episode_index"]) == int(excluded_episode):
            continue
        result.append(row)
    return result

def choose_targets(candidates, count):
    by_level = defaultdict(list)
    for row in candidates:
        by_level[int(row["skill_gear"])].append(row)
    levels = list(by_level)
    rng.shuffle(levels)
    selected = []
    used_ids = set()
    used_episodes = set()
    for level in levels:
        options = by_level[level][:]
        rng.shuffle(options)
        options.sort(
            key=lambda row: (
                int(row["episode_index"]) in used_episodes,
                abs(int(row.get("candidate_index", 5)) - 5),
            )
        )
        row = options[0]
        selected.append(row)
        used_ids.add(row["sample_id"])
        used_episodes.add(int(row["episode_index"]))
        if len(selected) == count:
            return selected
    remaining = [row for row in candidates if row["sample_id"] not in used_ids]
    rng.shuffle(remaining)
    remaining.sort(
        key=lambda row: (
            int(row["episode_index"]) in used_episodes,
            abs(int(row.get("candidate_index", 5)) - 5),
        )
    )
    selected.extend(remaining[: count - len(selected)])
    if len(selected) != count:
        raise RuntimeError(f"Only selected {len(selected)}/{count} targets")
    return selected

support_rows = []
eval_rows = []
selection_records = []
support_records = []
for group in range(7):
    test_by_episode = defaultdict(list)
    for row in impact_rows(test_rows, group):
        test_by_episode[int(row["episode_index"])].append(row)
    if len(test_by_episode) < 2:
        raise RuntimeError(f"group={group} needs at least two held-out episodes")
    support_candidates = []
    for episode, rows in test_by_episode.items():
        center = min(rows, key=lambda row: abs(int(row.get("candidate_index", 5)) - 5))
        support_candidates.append(center)
    rng.shuffle(support_candidates)
    support_candidates.sort(key=lambda row: abs(int(row["skill_gear"]) - 6))
    support = dict(support_candidates[0])
    support["valid_frames"] = int(support.get("valid_physical_frames", 60))
    support["eval_role"] = "stage2_heldout_support"
    support_rows.append(support)
    support_records.append(
        {
            "context_group": group,
            "ball_id": int(support["ball_id"]),
            "environment": support["environment"],
            "skill_level": int(support["skill_gear"]),
            "episode": int(support["source_episode_index"]),
            "start_frame": int(support["start_frame"]),
            "end_frame": int(support["end_frame"]),
            "sample_id": support["sample_id"],
        }
    )

    split_candidates = {
        "train_id": impact_rows(train_rows, group),
        "test_heldout": impact_rows(
            test_rows, group, excluded_episode=int(support["episode_index"])
        ),
    }
    for split_name, candidates in split_candidates.items():
        targets = choose_targets(candidates, 6)
        targets.sort(key=lambda row: (int(row["skill_gear"]), int(row["source_episode_index"]), int(row["start_frame"])))
        for slot, source_row in enumerate(targets):
            row = dict(source_row)
            row["valid_frames"] = int(row.get("valid_physical_frames", 60))
            row["eval_split"] = split_name
            row["eval_slot"] = slot
            sample_index = len(eval_rows)
            eval_rows.append(row)
            selection_records.append(
                {
                    "context_group": group,
                    "ball_id": int(row["ball_id"]),
                    "environment": row["environment"],
                    "eval_split": split_name,
                    "slot": slot,
                    "skill_level": int(row["skill_gear"]),
                    "sample_index": sample_index,
                    "episode": int(row["source_episode_index"]),
                    "start_frame": int(row["start_frame"]),
                    "end_frame": int(row["end_frame"]),
                }
            )

Path("$EVAL_META").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in eval_rows))
Path("$SUPPORT_META").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in support_rows))
columns = ["context_group", "ball_id", "environment", "eval_split", "slot", "skill_level", "sample_index", "episode", "start_frame", "end_frame"]
Path("$SELECTION").write_text("\t".join(columns) + "\n" + "".join("\t".join(str(row[key]) for key in columns) + "\n" for row in selection_records))
support_columns = ["context_group", "ball_id", "environment", "skill_level", "episode", "start_frame", "end_frame", "sample_id"]
Path("$SUPPORT_SELECTION").write_text("\t".join(support_columns) + "\n" + "".join("\t".join(str(row[key]) for key in support_columns) + "\n" for row in support_records))
print(f"[selection] supports={len(support_rows)} queries={len(eval_rows)} train_id=42 test_heldout=42")
PY

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=$TRAINING_JOB
model_checkpoint=$CKPT
context_table=$TABLE
condition=eef_swing_angle=[pose_t,pose_t+1],14D
normalization=train episodes only
stage2_support=one held-out test episode chunk per ball
stage2_support_reuse=adapt one Z per ball, then freeze and reuse for all 12 targets
train_id_targets=6 chunks per ball sampled only from train episodes
test_heldout_targets=6 chunks per ball sampled only from test episodes and excluding the support episode
stage1_context=matching training-time table Z
stage2_initial_context=mean of all 7 learned contexts
stage2_adapt_scope=context only, fp32
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_regularization=0.001
stage2_context_clamp=-1,1
stage2_spatial_loss=fixed polygon ROI, normalized, weight 6x
selection_seed=$SEED
comparison_layout=each split is 3 rows (GT, Stage1, Stage2) by 6 target columns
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
    NR > 1 && $1 >= lo && $1 <= hi { values = values (values ? "," : "") $7 }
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
    --support_metadata_path "$SUPPORT_META" \
    --support_count 1 \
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
    --metadata-path "$EVAL_META" \
    --dataset-base-path "$LOCAL_DATA" \
    --pred "Stage1_training_time_Z=$stage1_raw" \
    --pred "Stage2_shared_support_Z=$stage2_raw" \
    --output-dir "$comparisons" \
    --indices "$indices" \
    --width 224 \
    --height 224 \
    --fps "$FPS" \
    --quality 6 \
    --gt-resize-mode letterbox \
    --output-suffix "_gt_stage1_stage2_eefsa"
  echo "[shard_done] shard=$shard comparisons=$(find "$comparisons" -maxdepth 1 -name '*.mp4' | wc -l)"
}

run_shard 0 0 3 0 > "$OUT_DIR/shard0.worker.log" 2>&1 &
pid0=$!
run_shard 1 4 6 1 > "$OUT_DIR/shard1.worker.log" 2>&1 &
pid1=$!
status=0
wait "$pid0" || status=$?
wait "$pid1" || status=$?
if [[ "$status" -ne 0 ]]; then
  echo "At least one inference shard failed with status=$status" >&2
  exit "$status"
fi

cat "$OUT_DIR"/shard*/context_trajectory.jsonl > "$OUT_DIR/context_trajectory_all_balls.jsonl"

FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
for group in $(seq 0 6); do
  shard=$((group <= 3 ? 0 : 1))
  shard_compare=${OUT_DIR}/shard${shard}/comparisons
  environment=$(awk -F '\t' -v group="$group" 'NR > 1 && $1 == group { print $3; exit }' "$SELECTION")
  ball_id=$(awk -F '\t' -v group="$group" 'NR > 1 && $1 == group { print $2; exit }' "$SELECTION")
  short_environment=${environment%_lerobot}
  split_grids=()
  for split_name in train_id test_heldout; do
    ffmpeg_args=(-hide_banner -loglevel error -y)
    filter=""
    stack=""
    input_index=0
    while IFS=$'\t' read -r level sample_index episode; do
      sample_prefix=$(printf 'sample%04d_' "$sample_index")
      comparison=$(find "$shard_compare" -maxdepth 1 -name "${sample_prefix}*.mp4" -print -quit)
      [[ -n "$comparison" ]] || { echo "Missing comparison group=$group split=$split_name index=$sample_index" >&2; exit 5; }
      ffmpeg_args+=(-i "$comparison")
      filter+="[${input_index}:v]drawtext=fontfile=${FONT}:text='Ball ${ball_id} | ${split_name} | L${level} | ep${episode}':x=5:y=5:fontsize=14:fontcolor=white:box=1:boxcolor=black@0.78[v${input_index}];"
      stack+="[v${input_index}]"
      input_index=$((input_index + 1))
    done < <(awk -F '\t' -v group="$group" -v eval_split="$split_name" 'NR > 1 && $1 == group && $4 == eval_split { print $6 "\t" $7 "\t" $8 }' "$SELECTION")
    [[ "$input_index" -eq 6 ]] || { echo "Expected 6 columns for group=$group split=$split_name, got $input_index" >&2; exit 6; }
    filter+="${stack}hstack=inputs=6[v]"
    split_grid="$GRID_DIR/${short_environment}_${split_name}_6chunks_gt_stage1_stage2_grid.mp4"
    "$FFMPEG_BIN" "${ffmpeg_args[@]}" \
      -filter_complex "$filter" -map '[v]' -an -c:v libx264 -crf 20 \
      -pix_fmt yuv420p -movflags +faststart -shortest "$split_grid"
    split_grids+=("$split_grid")
  done
  "$FFMPEG_BIN" -hide_banner -loglevel error -y \
    -i "${split_grids[0]}" -i "${split_grids[1]}" \
    -filter_complex '[0:v][1:v]vstack=inputs=2[v]' -map '[v]' -an \
    -c:v libx264 -crf 20 -pix_fmt yuv420p -movflags +faststart -shortest \
    "$GRID_DIR/${short_environment}_trainid_vs_testheldout_combined_grid.mp4"
done

find "$OUT_DIR" -path '*/comparisons/*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
find "$GRID_DIR" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"

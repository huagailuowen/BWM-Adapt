#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pbdabs-s40-eval
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=360G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

CONFIG=configs/train/train_push_box_dense_play_absolute_eef_4fric_41f_stride20_c32_3env6chunk_alt200_stage1_16300.yaml
META=data/push_box_dense_play_absolute_eef_4fric_41f_stride20_20260720/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/various-action/libero_push_box_dense_play_mu0004_0025_0070_0130_50each_200eps_absolute_eef_action_lerobot_2026-07-20_hai-machine
TRAIN_OUTPUT=outputs/push_box_dense_play_absolute_eef_4fric_c32_3env6chunk_alt200_stage1_16300_20260720
CKPT=$TRAIN_OUTPUT/step-3500.safetensors
TABLE=$TRAIN_OUTPUT/step-3500.context_table.json
ACTIVE=0.004,0.025,0.07,0.13

OUT_DIR=outputs/infer_dense_play_abs4_step3500_stage1_stage2_full_episode_stride40_grid_pca_${SLURM_JOB_ID}
PLAN=$OUT_DIR/episode_plan.json
STAGE1_RAW=$OUT_DIR/stage1_raw
STAGE2_ANCHOR_RAW=$OUT_DIR/stage2_anchor_raw
STAGE2_RAW=$OUT_DIR/stage2_full_episode_raw
TRAJECTORY=$OUT_DIR/context_trajectory.jsonl
RENDERED=$OUT_DIR/episode_comparisons
LOCAL_ROOT=/tmp/$USER/dense_play_abs4_step3500_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/step-3500.safetensors
LOCAL_TABLE=$LOCAL_ROOT/step-3500.context_table.json

mkdir -p "$OUT_DIR" "$STAGE1_RAW" "$STAGE2_ANCHOR_RAW" "$STAGE2_RAW" \
  "$RENDERED" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=90896
training_checkpoint=$CKPT
training_context_table=$TABLE
dataset_metadata=$META
frictions=$ACTIVE
chunk_length=41
chunk_stride=40
support_policy=one episode per environment; all episode windows jointly update one latent
transfer_policy=one different episode per environment; infer every window with the learned latent
stage2_initialization=mean of active training-time context table
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
stage2_support_gradient_accumulation=true
rendering=overlap-aware episode stitching; GT/Stage1/Stage2; support and transfer 3x4 grids
EOF

(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" ]]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$SHARED_ROOT/Wan2.2-TI2V-5B.lock"

rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

.venv/bin/python scripts/make_grouped_context_episode_eval.py \
  --mode plan \
  --metadata-path "$META" \
  --plan-path "$PLAN" \
  --frictions "$ACTIVE" \
  --num-splits 2 \
  --chunk-stride 40

mapfile -t PLAN_VALUES < <(.venv/bin/python - "$PLAN" <<'PY'
import json
import sys

plan = json.load(open(sys.argv[1]))
for split in range(2):
    environments = [item for item in plan["environments"] if int(item["split_index"]) == split]
    sources = [int(item["source_index"]) for item in environments]
    indices = []
    for item in environments:
        indices.extend(int(index) for index in item["support_indices"])
        indices.extend(int(index) for index in item["transfer_indices"])
    print(",".join(map(str, sources)))
    print(",".join(map(str, indices)))
print(",".join(str(int(item["source_index"])) for item in plan["environments"]))
PY
)

SOURCES_0=${PLAN_VALUES[0]}
INDICES_0=${PLAN_VALUES[1]}
SOURCES_1=${PLAN_VALUES[2]}
INDICES_1=${PLAN_VALUES[3]}
SOURCES_ALL=${PLAN_VALUES[4]}

run_partition() {
  local gpu=$1
  local sources=$2
  local indices=$3
  local trajectory_part=$OUT_DIR/context_trajectory_part${gpu}.jsonl

  echo "[partition] gpu=$gpu sources=$sources windows=$(awk -F, '{print NF}' <<<"$indices")"
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer.py \
    --config "$CONFIG" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --physical_context_table_path "$LOCAL_TABLE" \
    --frame_stride 1 \
    --output_path "$STAGE1_RAW" \
    --sample_indices "$indices" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 20 \
    --quality 6 \
    --seed 20260721

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$CONFIG" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --stage2_ckpt_path "$LOCAL_CKPT" \
    --support_metadata_path "$META" \
    --ttt_support_same_episode \
    --ttt_support_gradient_accumulation \
    --ttt_adapt_scope context \
    --ttt_context_fp32 \
    --ttt_initial_context_table_path "$LOCAL_TABLE" \
    --ttt_context_table_path "$LOCAL_TABLE" \
    --ttt_context_active_values "$ACTIVE" \
    --ttt_context_trajectory_path "$trajectory_part" \
    --frame_stride 1 \
    --sample_indices "$sources" \
    --output_path "$STAGE2_ANCHOR_RAW" \
    --comparison_output_path "$OUT_DIR/internal_comparisons_unused_part${gpu}" \
    --stage2_inner_steps 40 \
    --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
    --stage2_inner_grad_clip 1.0 \
    --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min 0.0 \
    --stage2_context_clamp_max 1.0 \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 20 \
    --quality 6 \
    --seed 20260721

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer_context_episode_rollout.py \
    --config "$CONFIG" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --plan_path "$PLAN" \
    --trajectory_path "$trajectory_part" \
    --source_indices "$sources" \
    --episode_roles support,transfer \
    --raw_output_path "$STAGE2_RAW" \
    --frame_stride 1 \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 20 \
    --quality 6 \
    --seed 20260721
}

run_partition 0 "$SOURCES_0" "$INDICES_0" &
PID_0=$!
run_partition 1 "$SOURCES_1" "$INDICES_1" &
PID_1=$!
wait "$PID_0"
wait "$PID_1"

cat "$OUT_DIR/context_trajectory_part0.jsonl" "$OUT_DIR/context_trajectory_part1.jsonl" > "$TRAJECTORY"

.venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
  --table-path "$LOCAL_TABLE" \
  --trajectory-path "$TRAJECTORY" \
  --active-frictions "$ACTIVE" \
  --id-indices "$SOURCES_ALL" \
  --ood-indices "" \
  --output-svg "$OUT_DIR/active_table_context_trajectory_pca.svg" \
  --output-csv "$OUT_DIR/context_trajectory_summary.csv" \
  --title "Dense-play absolute-EEF step 3500: full-episode Stage2 context adaptation" \
  --parameter-label "mu"

.venv/bin/python scripts/make_grouped_context_episode_eval.py \
  --mode render \
  --metadata-path "$META" \
  --plan-path "$PLAN" \
  --dataset-base-path "$BASE" \
  --stage1-pred-dir "$STAGE1_RAW" \
  --stage2-pred-dir "$STAGE2_RAW" \
  --output-dir "$RENDERED" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

find "$RENDERED" -type f -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/videos.txt"
echo "[summary] output=$OUT_DIR videos=$(wc -l < "$OUT_DIR/videos.txt") pca=$OUT_DIR/active_table_context_trajectory_pca.svg"

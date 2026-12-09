#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=realfric-eval16
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=360G
#SBATCH --time=24:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

SNAPSHOT=outputs/inference_snapshots/real_friction_slope_95512_step1859_table2100
CKPT=${SNAPSHOT}/step-1859.safetensors
TABLE=${SNAPSHOT}/step-2100.context_table.json
CONFIG=${SNAPSHOT}/train_config.yaml
META=${SNAPSHOT}/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/friction_slope

OUT_DIR=outputs/infer_real_friction_slope_95512_step1859_table2100_gt_stage1_stage2_8each_${SLURM_JOB_ID}
LOCAL_ROOT=/tmp/${USER}/real_friction_slope_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
LOCAL_CKPT=${LOCAL_ROOT}/step-1859.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-2100.context_table.json

INDICES_120=0,280,560,840,1120,1400,1680,1960
INDICES_240=1961,2295,2630,2964,3299,3633,3968,4302
SEED=20260803
FPS=15

mkdir -p "$OUT_DIR" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm
trap 'find "$LOCAL_ROOT" -depth -delete 2>/dev/null || true' EXIT

for required in "$CKPT" "$TABLE" "$CONFIG" "$META"; do
  if [ ! -f "$required" ]; then
    echo "Missing snapshot input: $required" >&2
    exit 3
  fi
done

rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    echo "[stage] populate shared model cache ${LOCAL_MODEL}"
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  else
    echo "[stage] reuse shared model cache ${LOCAL_MODEL}"
  fi
) 9>"$MODEL_LOCK"

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=95512
model_checkpoint=$CKPT
context_table=$TABLE
model_step=1859
context_step=2100
environments=sandpaper-box-120_lerobot,sandpaper-box-240_lerobot
chunks_per_environment=8
indices_120=$INDICES_120
indices_240=$INDICES_240
stage1_context=environment_training_time_table_entry
stage2_initial_context=two_environment_table_mean
stage2_support=query_chunk
stage2_adapt_scope=context_only
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
frame_stride=2
model_frames=41
video_fps=$FPS
EOF

cat > "$OUT_DIR/selection.tsv" <<'EOF'
environment	friction_mu	sample_index	episode	start_frame	end_frame
sandpaper-box-120_lerobot	120	0	0	0	79
sandpaper-box-120_lerobot	120	280	2	22	101
sandpaper-box-120_lerobot	120	560	4	66	145
sandpaper-box-120_lerobot	120	840	7	28	107
sandpaper-box-120_lerobot	120	1120	9	75	154
sandpaper-box-120_lerobot	120	1400	13	72	151
sandpaper-box-120_lerobot	120	1680	17	25	104
sandpaper-box-120_lerobot	120	1960	19	101	180
sandpaper-box-240_lerobot	240	1961	0	0	79
sandpaper-box-240_lerobot	240	2295	1	179	258
sandpaper-box-240_lerobot	240	2630	3	176	255
sandpaper-box-240_lerobot	240	2964	5	110	189
sandpaper-box-240_lerobot	240	3299	7	83	162
sandpaper-box-240_lerobot	240	3633	9	38	117
sandpaper-box-240_lerobot	240	3968	16	12	91
sandpaper-box-240_lerobot	240	4302	19	171	250
EOF

run_environment() {
  local label=$1
  local indices=$2
  local gpu=$3
  local env_out=${OUT_DIR}/${label}
  local stage1_raw=${env_out}/stage1_raw
  local stage2_raw=${env_out}/stage2_raw
  local comparisons=${env_out}/gt_stage1_stage2

  mkdir -p "$stage1_raw" "$stage2_raw" "$comparisons"
  echo "[start] label=$label gpu=$gpu indices=$indices"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer.py \
    --config "$CONFIG" \
    --dataset_metadata_path "$META" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --physical_context_table_path "$LOCAL_TABLE" \
    --output_path "$stage1_raw" \
    --sample_indices "$indices" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps "$FPS" \
    --quality 6 \
    --seed "$SEED"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$CONFIG" \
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
    --ttt_context_trajectory_path "${env_out}/context_trajectory.jsonl" \
    --ttt_context_pca_output_path "${env_out}/context_trajectory.svg" \
    --sample_indices "$indices" \
    --output_path "$stage2_raw" \
    --comparison_output_path "${env_out}/internal_comparisons_unused" \
    --stage2_inner_steps 40 \
    --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
    --stage2_inner_grad_clip 1.0 \
    --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min 0.0 \
    --stage2_context_clamp_max 1.0 \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps "$FPS" \
    --quality 6 \
    --seed "$SEED"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --pred "Stage1_training_time_Z=$stage1_raw" \
    --pred "Stage2_inference_time_TTT=$stage2_raw" \
    --output-dir "$comparisons" \
    --indices "$indices" \
    --width 224 \
    --height 224 \
    --fps "$FPS" \
    --quality 6 \
    --output-suffix "_gt_stage1_stage2"

  find "$comparisons" -maxdepth 1 -name '*.mp4' -printf '%p\n' \
    | sort > "${env_out}/comparison_videos.txt"
  echo "[done] label=$label comparisons=$(wc -l < "${env_out}/comparison_videos.txt")"
}

run_environment grit120 "$INDICES_120" 0 > "$OUT_DIR/grit120.worker.log" 2>&1 &
pid120=$!
run_environment grit240 "$INDICES_240" 1 > "$OUT_DIR/grit240.worker.log" 2>&1 &
pid240=$!

status=0
wait "$pid120" || status=$?
wait "$pid240" || status=$?

if [ "$status" -ne 0 ]; then
  echo "At least one environment worker failed with status=$status" >&2
  exit "$status"
fi

find "$OUT_DIR" -path '*/gt_stage1_stage2/*.mp4' -printf '%p\n' \
  | sort > "$OUT_DIR/all_comparison_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/all_comparison_videos.txt") output=$OUT_DIR"

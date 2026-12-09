#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=stickbal-xfer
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
SOURCE_INFER_JOB=98738
STEP=5500
TRAIN_ROOT=outputs/real_stick_balance_8env_120raw_stride3_80lift_c32_random_stable_4gpu_3env6action_stage1_5500_${TRAINING_JOB}
SOURCE_ROOT=outputs/infer_real_stick_balance_${TRAINING_JOB}_step${STEP}_8env_6ep_gt_stage1_stage2_${SOURCE_INFER_JOB}
CONFIG=configs/train/train_real_stick_balance_8env_120raw_stride3_80lift_curriculum_c32_random_stable_4gpu_3env6action_stage1_5500.yaml
CKPT=${TRAIN_ROOT}/step-${STEP}.safetensors
META=${SOURCE_ROOT}/eval_metadata.jsonl
SOURCE_DATA=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets_real/stick_balance

OUT_DIR=outputs/infer_real_stick_balance_${TRAINING_JOB}_supportz_transfer_2x5_from${SOURCE_INFER_JOB}_${SLURM_JOB_ID}
LOCAL_ROOT=/tmp/${USER}/stick_balance_transfer_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
LOCAL_DATA=${SHARED_ROOT}/datasets_real/stick_balance_20260810
LOCAL_CKPT=${LOCAL_ROOT}/step-${STEP}.safetensors

for required in "$CONFIG" "$CKPT" "$META" \
  "${SOURCE_ROOT}/shard0/context_trajectory.jsonl" \
  "${SOURCE_ROOT}/shard1/context_trajectory.jsonl"; do
  [[ -s "$required" ]] || { echo "Missing transfer input: $required" >&2; exit 3; }
done

mkdir -p "$OUT_DIR" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm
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
protocol=one support episode learns Z; fixed final Z transfers to five different episodes in the same environment
support_per_environment=1
query_per_environment=5 distinct episodes
stage2_adaptation=the existing 40-step fp32 context-only TTT trajectory from source job $SOURCE_INFER_JOB
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
frame_stride=3
model_frames=41
raw_span=120
grid_layout=top row GT; bottom row prediction using support-learned Z
EOF

cat > "$OUT_DIR/support_query_mapping.tsv" <<'EOF'
group	environment	support_index	support_episode	query_indices	query_episodes
0	stick-L3left-R0_lerobot	9	1	13,47,96,104,122	2,9,19,20,24
1	stick-L2left-R0_lerobot	167	5	197,211,233,248,252	11,14,18,21,22
2	stick-L1left-R0_lerobot	311	5	359,372,398,414,429	14,17,22,25,28
3	stick-L0-R0_lerobot	458	4	486,491,531,537,578	10,11,19,20,28
4	stick-L0-R1right_lerobot	599	2	643,658,667,728,733	11,14,16,28,29
5	stick-L0-R2right_lerobot	746	2	779,794,803,837,868	8,11,13,20,26
6	stick-L0-R3right_lerobot	932	8	939,949,958,994,1036	9,11,13,20,29
7	stick-L0-R4right_lerobot	1069	5	1099,1138,1167,1178,1183	11,19,25,27,28
EOF

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

run_transfer_shard() {
  local shard=$1
  local gpu=$2
  local sources=$3
  local mapping=$4
  local shard_out=${OUT_DIR}/shard${shard}
  mkdir -p "$shard_out/raw" "$shard_out/grids"
  echo "[shard_start] shard=$shard gpu=$gpu sources=$sources"
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer_context_transfer_grid.py \
    --config "$CONFIG" \
    --dataset_base_path "$LOCAL_DATA" \
    --dataset_metadata_path "$META" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --trajectory_path "${SOURCE_ROOT}/shard${shard}/context_trajectory.jsonl" \
    --source_indices "$sources" \
    --target_indices_by_source "$mapping" \
    --target_selection distinct_episodes \
    --targets_per_source 5 \
    --raw_output_path "$shard_out/raw" \
    --grid_output_path "$shard_out/grids" \
    --plan_output_path "$shard_out/transfer_plan.json" \
    --skip_existing \
    --parameter_label "environment_Z" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 7 \
    --quality 6 \
    --seed 20260812
  echo "[shard_done] shard=$shard grids=$(find "$shard_out/grids" -maxdepth 1 -name '*.mp4' | wc -l)"
}

run_transfer_shard 0 0 \
  "9,167,311,458" \
  "9:13,47,96,104,122;167:197,211,233,248,252;311:359,372,398,414,429;458:486,491,531,537,578" \
  > "$OUT_DIR/shard0.worker.log" 2>&1 &
pid0=$!

run_transfer_shard 1 1 \
  "599,746,932,1069" \
  "599:643,658,667,728,733;746:779,794,803,837,868;932:939,949,958,994,1036;1069:1099,1138,1167,1178,1183" \
  > "$OUT_DIR/shard1.worker.log" 2>&1 &
pid1=$!

status=0
wait "$pid0" || status=$?
wait "$pid1" || status=$?
[[ "$status" -eq 0 ]] || { echo "Transfer shard failed status=$status" >&2; exit "$status"; }

find "$OUT_DIR" -path '*/raw/*.mp4' -printf '%p\n' | sort > "$OUT_DIR/raw_videos.txt"
find "$OUT_DIR" -path '*/grids/*.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
echo "[summary] raw=$(wc -l < "$OUT_DIR/raw_videos.txt") grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"

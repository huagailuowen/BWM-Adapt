#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-o14-r32-s2
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=360G
#SBATCH --time=08:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 STAGE1_INFERENCE_JOB_ID" >&2
  exit 2
fi

STAGE1_JOB_ID=$1
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

ID_INDICES=5,105,205,305,355,425,495,595,695,795
OOD_INDICES=15,95,175,265,345,455,535,625,705,785
ALL_INDICES=${ID_INDICES},${OOD_INDICES}
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine
STAGE1_ROOT=outputs/infer_event80_orig1400_vs_randomc32_stage1_10common_${STAGE1_JOB_ID}

ORIG_CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_shared_stage1_20groups_twonew_16300.yaml
ORIG_CKPT=outputs/curc32s20twonew_88930/step-5766.safetensors
ORIG_TABLE=outputs/curc32s20twonew_88930/step-5766.context_table.json
ORIG_ACTIVE=0.002,0.034,0.075,0.1225,0.2,0.05,0.018,0.1475,0.0975,0.0625,0.042,0.11,0.026,0.135,0.01,0.172222,0.085,0.07,0.08,0.0575
RAND_CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_random_stage1_15300.yaml
RAND_CKPT=outputs/curc32r65ib2-nc015_88823/step-7272.safetensors
RAND_TABLE=outputs/curc32r65ib2-nc015_88823/step-7272.context_table.json
RAND_ACTIVE=${ORIG_ACTIVE},0.09,0.0468,0.1025,0.0388,0.115,0.0308,0.1275,0.0228,0.14,0.0148,0.155556,0.0068,0.183333,0.0725,0.0775

OUT_DIR=outputs/infer_event80_orig1400_randomc32_stage2_id10_ood10_from${STAGE1_JOB_ID}_${SLURM_JOB_ID}
LOCAL_ROOT=/tmp/${USER}/bwm_event80_o14_r32_s2_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
mkdir -p "$OUT_DIR" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

if [ ! -d "$STAGE1_ROOT/orig1400_raw" ] || [ ! -d "$STAGE1_ROOT/randomc32_raw" ]; then
  echo "Missing Stage1 predictions under ${STAGE1_ROOT}" >&2
  exit 3
fi

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    echo "[stage] populate shared Wan model cache ${LOCAL_MODEL}"
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  else
    echo "[stage] reuse shared Wan model cache ${LOCAL_MODEL}"
  fi
) 9>"$MODEL_LOCK"

rsync -a "$ORIG_CKPT" "$LOCAL_ROOT/orig_step5766.safetensors"
rsync -a "$ORIG_TABLE" "$LOCAL_ROOT/orig_step5766.context_table.json"
rsync -a "$RAND_CKPT" "$LOCAL_ROOT/random_step7272.safetensors"
rsync -a "$RAND_TABLE" "$LOCAL_ROOT/random_step7272.context_table.json"

run_variant() {
  local name=$1
  local config=$2
  local ckpt=$3
  local table=$4
  local active_frictions=$5
  local stage1_raw=$6
  local variant_dir=${OUT_DIR}/${name}
  local stage2_raw=${variant_dir}/stage2_raw
  mkdir -p "$stage2_raw" "$variant_dir/id_gt_stage1_stage2" "$variant_dir/ood_gt_stage2"

  .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$config" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$ckpt" \
    --stage2_ckpt_path "$ckpt" \
    --support_metadata_path "$META" \
    --ttt_support_same_as_query \
    --ttt_adapt_scope context \
    --ttt_initial_context_table_path "$table" \
    --ttt_context_table_path "$table" \
    --ttt_context_trajectory_path "$variant_dir/context_trajectory.jsonl" \
    --ttt_context_pca_output_path "$variant_dir/full_table_context_trajectory.svg" \
    --sample_indices "$ALL_INDICES" \
    --output_path "$stage2_raw" \
    --comparison_output_path "$variant_dir/internal_comparisons_unused" \
    --stage2_inner_steps 40 \
    --stage2_inner_lr 0.60 \
    --stage2_inner_lr_schedule "0.60:10,0.30:10,0.10:10,0.03:10" \
    --stage2_inner_grad_clip 1.0 \
    --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min 0.0 \
    --stage2_context_clamp_max 1.0 \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 20 \
    --quality 6 \
    --seed 20260710

  .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --pred "Stage1=$stage1_raw" \
    --pred "Stage2_TTT=$stage2_raw" \
    --output-dir "$variant_dir/id_gt_stage1_stage2" \
    --indices "$ID_INDICES" \
    --width 224 --height 224 --fps 20 --quality 6

  .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --pred "Stage2_TTT=$stage2_raw" \
    --output-dir "$variant_dir/ood_gt_stage2" \
    --indices "$OOD_INDICES" \
    --width 224 --height 224 --fps 20 --quality 6

  .venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
    --table-path "$table" \
    --trajectory-path "$variant_dir/context_trajectory.jsonl" \
    --active-frictions "$active_frictions" \
    --id-indices "$ID_INDICES" \
    --ood-indices "$OOD_INDICES" \
    --output-svg "$variant_dir/active_table_context_trajectory.svg" \
    --output-csv "$variant_dir/context_direction_summary.csv" \
    --title "${name}: ID and held-out Stage2 C trajectories"

  find "$variant_dir/id_gt_stage1_stage2" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$variant_dir/id_videos.txt"
  find "$variant_dir/ood_gt_stage2" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$variant_dir/ood_videos.txt"
  echo "[${name}] id=$(wc -l < "$variant_dir/id_videos.txt") ood=$(wc -l < "$variant_dir/ood_videos.txt")"
}

echo "[start] stage1_job=${STAGE1_JOB_ID} id=${ID_INDICES} ood=${OOD_INDICES} output=${OUT_DIR}"
CUDA_VISIBLE_DEVICES=0 run_variant \
  orig1400 "$ORIG_CONFIG" "$LOCAL_ROOT/orig_step5766.safetensors" "$LOCAL_ROOT/orig_step5766.context_table.json" "$ORIG_ACTIVE" "$STAGE1_ROOT/orig1400_raw" \
  > "$OUT_DIR/orig1400.log" 2>&1 &
orig_pid=$!

CUDA_VISIBLE_DEVICES=1 run_variant \
  randomc32 "$RAND_CONFIG" "$LOCAL_ROOT/random_step7272.safetensors" "$LOCAL_ROOT/random_step7272.context_table.json" "$RAND_ACTIVE" "$STAGE1_ROOT/randomc32_raw" \
  > "$OUT_DIR/randomc32.log" 2>&1 &
random_pid=$!

status=0
wait "$orig_pid" || status=1
wait "$random_pid" || status=1
find "$OUT_DIR" -path '*/id_gt_stage1_stage2/*.mp4' -o -path '*/ood_gt_stage2/*.mp4' | sort > "$OUT_DIR/all_comparison_videos.txt"
echo "[summary] status=${status} videos=$(wc -l < "$OUT_DIR/all_comparison_videos.txt") output=${OUT_DIR}"
exit "$status"

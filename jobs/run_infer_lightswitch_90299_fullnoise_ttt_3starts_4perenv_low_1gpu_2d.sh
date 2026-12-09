#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls90299-t0-3s
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

CONFIG=configs/train/train_lightswitch_fixedclose_nopause_environment4_c32_model1000_alternating200_independent_windows_stage1_16300.yaml
CKPT=outputs/frozen_eval_checkpoints/90299/step-3696.safetensors
TABLE=outputs/frozen_eval_checkpoints/90299/step-3696.context_table.json
META=data/lightswitch_fixedclose_nopause_bwm_10fps41_20260715/environment4_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_200eps_hai-machine_lerobot

# Four distinct episodes per environment, with two blue-button and two
# red-button single-event chunks. Starts span early, middle, and late windows.
NEITHER=0,374,1224,784
RED_ONLY=7,475,1027,968
BLUE_ONLY=33,120,718,1137
BOTH=36,288,663,1182
ALL=$NEITHER,$RED_ONLY,$BLUE_ONLY,$BOTH
REPRESENTATIVES=0,7,33,36

OUT=outputs/infer_lightswitch_90299_step3696_fullnoise_ttt_3starts_4perenv_${SLURM_JOB_ID}
STAGE1_RAW=$OUT/stage1_raw
SUPPORT_META=$OUT/support_4perenv.jsonl
LOCAL=/tmp/$USER/lightswitch_90299_fullnoise_3starts_${SLURM_JOB_ID}
SHARED=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL/model.safetensors
LOCAL_TABLE=$LOCAL/context_table.json

mkdir -p "$OUT" "$LOCAL" "$SHARED" logs/slurm

cat > "$OUT/evaluation_manifest.txt" <<EOF
teacher_job=90299
checkpoint=$CKPT
context_table=$TABLE
partition=yejin-lo
gpu=h200:1
comparison=GT,oracle_Stage1,fullnoise_Stage2
stage2_fixed_timestep_index=0
stage2_timestep_semantics=scheduler maximum-noise endpoint
stage2_support=4 chunks shared within each environment
stage2_support_selection=2 blue-button plus 2 red-button single-event chunks from 4 distinct episodes
stage2_initial_context=three shared Uniform(0,1) C32 starts
stage2_initial_seeds=2026072501,2026072502,2026072503
stage2_schedule=3.0:20,1.5:20,0.5:20,0.15:20
stage2_context_regularization=0
stage2_context_dtype=fp32
stage2_gradient_clip=1.0
frame_stride=3
neither=$NEITHER
red_only=$RED_ONLY
blue_only=$BLUE_ONLY
both=$BOTH
expected_comparison_videos=48
EOF

# Build an exact 16-row support set without changing or committing dataset files.
awk -v wanted="$ALL" '
  BEGIN {
    count = split(wanted, values, ",")
    for (i = 1; i <= count; ++i) {
      keep[values[i] + 1] = 1
    }
  }
  keep[NR] { print }
' "$META" > "$SUPPORT_META"

if [ "$(wc -l < "$SUPPORT_META")" -ne 16 ]; then
  echo "Expected 16 support rows in $SUPPORT_META" >&2
  exit 1
fi

(
  flock 9
  if [ ! -f "$LOCAL_MODEL/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$SHARED/Wan2.2-TI2V-5B.lock"

rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

nvidia-smi

if [ ! -f "$OUT/stage1_complete" ]; then
  rm -rf "$STAGE1_RAW"
  mkdir -p "$STAGE1_RAW"
  .venv/bin/python scripts/infer.py \
    --config "$CONFIG" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --physical_context_table_path "$LOCAL_TABLE" \
    --frame_stride 3 \
    --sample_indices "$ALL" \
    --output_path "$STAGE1_RAW" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 10 \
    --quality 6 \
    --seed 20260725
  touch "$OUT/stage1_complete"
fi

run_start() {
  local tag=$1
  local initial_seed=$2
  local root=$OUT/$tag
  local stage2_raw=$root/stage2_raw
  local comparisons=$root/comparisons

  if [ -f "$root/complete" ]; then
    echo "[skip] completed random start $tag"
    return
  fi

  rm -rf "$root"
  mkdir -p "$stage2_raw" "$comparisons/neither" "$comparisons/red_only" \
    "$comparisons/blue_only" "$comparisons/both"

  .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$CONFIG" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --stage2_ckpt_path "$LOCAL_CKPT" \
    --support_metadata_path "$SUPPORT_META" \
    --support_count 4 \
    --ttt_support_gradient_accumulation \
    --ttt_adapt_scope context \
    --ttt_context_fp32 \
    --ttt_initial_context_random_shared \
    --ttt_initial_context_random_seed "$initial_seed" \
    --ttt_initial_context_table_path "$LOCAL_TABLE" \
    --ttt_context_table_path "$LOCAL_TABLE" \
    --ttt_context_active_values 0,1,2,3 \
    --ttt_context_trajectory_path "$root/context_trajectory.jsonl" \
    --stage2_fixed_timestep_index 0 \
    --frame_stride 3 \
    --sample_indices "$ALL" \
    --output_path "$stage2_raw" \
    --comparison_output_path "$root/internal_comparisons_unused" \
    --stage2_inner_steps 80 \
    --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule "3.0:20,1.5:20,0.5:20,0.15:20" \
    --stage2_inner_grad_clip 1.0 \
    --stage2_context_reg_weight 0.0 \
    --stage2_context_clamp_min 0.0 \
    --stage2_context_clamp_max 1.0 \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 10 \
    --quality 6 \
    --seed 20260725

  for spec in \
    "neither:$NEITHER" \
    "red_only:$RED_ONLY" \
    "blue_only:$BLUE_ONLY" \
    "both:$BOTH"; do
    local environment=${spec%%:*}
    local indices=${spec#*:}
    .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
      --metadata-path "$META" \
      --dataset-base-path "$BASE" \
      --pred "OracleStage1=$STAGE1_RAW" \
      --pred "FullNoiseStage2_${tag}=$stage2_raw" \
      --output-dir "$comparisons/$environment" \
      --indices "$indices" \
      --width 224 \
      --height 224 \
      --fps 10 \
      --quality 6
  done

  .venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
    --table-path "$LOCAL_TABLE" \
    --trajectory-path "$root/context_trajectory.jsonl" \
    --active-frictions 0,1,2,3 \
    --id-indices "$REPRESENTATIVES" \
    --ood-indices "" \
    --output-svg "$root/context_trajectory_pca.svg" \
    --output-csv "$root/context_trajectory_active_summary.csv" \
    --title "LightSwitch 90299 full-noise Stage2: $tag, init seed $initial_seed" \
    --parameter-label "environment"

  find "$comparisons" -type f -name '*.mp4' -printf '%p\n' | sort > "$root/comparison_videos.txt"
  if [ "$(wc -l < "$root/comparison_videos.txt")" -ne 16 ]; then
    echo "Expected 16 comparison videos for $tag" >&2
    exit 1
  fi
  touch "$root/complete"
}

run_start start01 2026072501
run_start start02 2026072502
run_start start03 2026072503

find "$OUT"/start*/comparisons -type f -name '*.mp4' -printf '%p\n' | sort \
  > "$OUT/all_48_comparison_videos.txt"
if [ "$(wc -l < "$OUT/all_48_comparison_videos.txt")" -ne 48 ]; then
  echo "Expected 48 total comparison videos" >&2
  exit 1
fi

echo "[summary] comparisons=48 output=$OUT"

#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls90299-cf64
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

# Eight spread-out episodes per environment. Each pair is one blue-only event
# window and one red-only event window from the same episode.
NEITHER=0,1,369,374,783,784,1060,1059,1151,1150,1224,1223,1330,1334,1428,1424
RED_ONLY=7,8,281,277,470,475,754,755,848,849,967,968,1027,1026,1447,1446
BLUE_ONLY=33,32,115,120,449,448,718,719,900,899,1136,1137,1230,1229,1439,1440
BOTH=36,37,284,288,537,536,663,662,882,877,1100,1104,1183,1182,1414,1409
GROUPED_INDICES="0:$NEITHER;1:$RED_ONLY;2:$BLUE_ONLY;3:$BOTH"

OUT=outputs/infer_lightswitch_90299_step3696_counterfactual_16perenv_${SLURM_JOB_ID}
RAW=$OUT/raw
COMPARE=$OUT/gt_plus_three_wrong_contexts
LOCAL=/tmp/$USER/lightswitch_90299_counterfactual_${SLURM_JOB_ID}
SHARED=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL/model.safetensors
LOCAL_TABLE=$LOCAL/context_table.json

mkdir -p "$RAW" "$COMPARE/neither" "$COMPARE/red_only" "$COMPARE/blue_only" \
  "$COMPARE/both" "$LOCAL" "$SHARED" logs/slurm

cat > "$OUT/evaluation_manifest.txt" <<EOF
teacher_job=90299
checkpoint=$CKPT
context_table=$TABLE
frame_stride=3
source_chunks_per_environment=16
source_selection=8 spread-out episodes per environment, one blue-event and one red-event chunk per episode
predictions_per_source=the other three endpoint contexts only
comparison=GT plus three wrong-context predictions
same_seed_across_wrong_contexts=true
neither=$NEITHER
red_only=$RED_ONLY
blue_only=$BLUE_ONLY
both=$BOTH
EOF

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

.venv/bin/python scripts/infer_lightswitch_counterfactual_contexts.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" \
  --frame_stride 3 \
  --sample_indices_by_group "$GROUPED_INDICES" \
  --raw_output_path "$RAW" \
  --manifest_output_path "$OUT/counterfactual_manifest.json" \
  --skip_existing \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260724

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "WrongC_red_only=$RAW/context_env1_red_only" \
  --pred "WrongC_blue_only=$RAW/context_env2_blue_only" \
  --pred "WrongC_both=$RAW/context_env3_both" \
  --output-dir "$COMPARE/neither" --indices "$NEITHER" \
  --width 224 --height 224 --fps 10 --quality 6

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "WrongC_neither=$RAW/context_env0_neither" \
  --pred "WrongC_blue_only=$RAW/context_env2_blue_only" \
  --pred "WrongC_both=$RAW/context_env3_both" \
  --output-dir "$COMPARE/red_only" --indices "$RED_ONLY" \
  --width 224 --height 224 --fps 10 --quality 6

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "WrongC_neither=$RAW/context_env0_neither" \
  --pred "WrongC_red_only=$RAW/context_env1_red_only" \
  --pred "WrongC_both=$RAW/context_env3_both" \
  --output-dir "$COMPARE/blue_only" --indices "$BLUE_ONLY" \
  --width 224 --height 224 --fps 10 --quality 6

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "WrongC_neither=$RAW/context_env0_neither" \
  --pred "WrongC_red_only=$RAW/context_env1_red_only" \
  --pred "WrongC_blue_only=$RAW/context_env2_blue_only" \
  --output-dir "$COMPARE/both" --indices "$BOTH" \
  --width 224 --height 224 --fps 10 --quality 6

find "$COMPARE" -type f -name '*.mp4' -printf '%p\n' | sort > "$OUT/fourway_comparison_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT/fourway_comparison_videos.txt") output=$OUT"

#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls90299-rb-ctrl
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

CONFIG=configs/train/train_lightswitch_fixedclose_nopause_environment4_c32_model1000_alternating200_independent_windows_stage1_16300.yaml
SOURCE=outputs/lightswitch_fixedclose_nopause_environment4_c32_model1000_alt200_pergpu16_high2gpu_90299
CKPT=$SOURCE/step-3696.safetensors
TABLE=$SOURCE/step-3696.context_table.json
META=data/lightswitch_fixedclose_nopause_bwm_10fps41_20260715/environment4_train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/robomme-lightSwitch/robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_200eps_hai-machine_lerobot
BRIDGE_EVAL=outputs/infer_lightswitch_bridge91927_step1500_globalinit_env4_redblue_92170
BRIDGE_STAGE1=$BRIDGE_EVAL/stage1_raw

# Red then blue for each environment: neither, red-only, blue-only, both.
SOURCES=1,0,23,21,28,29,37,36
OUT=outputs/infer_lightswitch_90299_step3696_env4_redblue_bridge_control_${SLURM_JOB_ID}
OLD_STAGE1=$OUT/original4latent_stage1_raw
GT_OLD=$OUT/gt_original4latent_stage1
GT_OLD_BRIDGE=$OUT/gt_original4latent_bridge_stage1
GRID=$OUT/environment_redblue_grids
LOCAL=/tmp/$USER/lightswitch_90299_redblue_control_${SLURM_JOB_ID}
SHARED=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL/model.safetensors
LOCAL_TABLE=$LOCAL/context_table.json

mkdir -p "$OLD_STAGE1" "$GT_OLD" "$GT_OLD_BRIDGE" "$GRID" "$LOCAL" "$SHARED" logs/slurm

cat > "$OUT/evaluation_manifest.txt" <<EOF
control_checkpoint=$CKPT
control_context_table=$TABLE
bridge_checkpoint=outputs/lightswitch_fixedclose_nopause_environment4_c32_global_bridge_from90299_4300_91927/step-1500.safetensors
source_indices=$SOURCES
comparison=GT,original_4latent_stage1,bridge_step1500_stage1
frame_stride=3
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

.venv/bin/python scripts/infer.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" \
  --frame_stride 3 \
  --output_path "$OLD_STAGE1" \
  --sample_indices "$SOURCES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 10 \
  --quality 6 \
  --seed 20260724

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Original4Latent=$OLD_STAGE1" \
  --output-dir "$GT_OLD" \
  --indices "$SOURCES" \
  --width 224 --height 224 --fps 10 --quality 6

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Original4Latent=$OLD_STAGE1" \
  --pred "BridgeStep1500=$BRIDGE_STAGE1" \
  --output-dir "$GT_OLD_BRIDGE" \
  --indices "$SOURCES" \
  --width 224 --height 224 --fps 10 --quality 6

for spec in \
  "0 neither 1 0" \
  "1 red_only 23 21" \
  "2 blue_only 28 29" \
  "3 both 37 36"; do
  read -r env label red_index blue_index <<< "$spec"
  red_file=$(find "$GT_OLD_BRIDGE" -maxdepth 1 -name "$(printf 'sample%04d_*' "$red_index").mp4" -print -quit)
  blue_file=$(find "$GT_OLD_BRIDGE" -maxdepth 1 -name "$(printf 'sample%04d_*' "$blue_index").mp4" -print -quit)
  if [ -z "$red_file" ] || [ -z "$blue_file" ]; then
    echo "Missing comparison video for environment $env: red=$red_file blue=$blue_file" >&2
    exit 1
  fi
  ffmpeg -hide_banner -loglevel error -y \
    -i "$red_file" -i "$blue_file" \
    -filter_complex "[0:v][1:v]vstack=inputs=2[v]" \
    -map "[v]" -an -c:v libx264 -crf 20 -pix_fmt yuv420p -shortest \
    "$GRID/environment${env}_${label}_red_top_blue_bottom_gt_original_bridge.mp4"
done

find "$GT_OLD" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT/gt_original_videos.txt"
find "$GT_OLD_BRIDGE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT/threeway_videos.txt"
find "$GRID" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT/grid_videos.txt"
echo "[summary] old=$(wc -l < "$OUT/gt_original_videos.txt") threeway=$(wc -l < "$OUT/threeway_videos.txt") grids=$(wc -l < "$OUT/grid_videos.txt") output=$OUT"

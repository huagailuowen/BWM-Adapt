#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=inf6f-c32-m40-30
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

INDICES=0,10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,160,170,180,190,200,210,220,230,240,250,260,270,280,290
META=data/push_box_bwm_6fric_50pairs_straight_jitter_35_35_hidden_straight_65_105_c1latent/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_6fric_50pairs_straight_jitter_35_35_direct_lerobot_hai-machine_2026-06-29

C32_CONFIG=configs/train/train_push_box_6fric_65_105_grouped_c32_sharedinit_alternating4f4a_stage1_6k.yaml
C32_CKPT=outputs/push_box_6fric_65_105_grouped_c32_sharedinit_alternating4f4a_stage1_6k_2gpu_88730/step-5000.safetensors
C32_TABLE=outputs/push_box_6fric_65_105_grouped_c32_sharedinit_alternating4f4a_stage1_6k_2gpu_88730/step-5000.context_table.json
C32_LOOKUP_RAW=outputs/infer_6fric_65_105_grouped_c32_30cases_88806/c32_raw

OUT_DIR=outputs/infer_6fric_c32_meaninner40_ttt_30cases_${SLURM_JOB_ID}
RAW_DIR="$OUT_DIR/c32_mean_inner40_ttt_raw"
CMP_DIR="$OUT_DIR/comparisons"
SHEET_DIR="$OUT_DIR/sheets"
mkdir -p "$RAW_DIR" "$CMP_DIR" "$SHEET_DIR" logs/slurm

SHARED_TMP_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B
LOCAL_CKPT_DIR=${SHARED_TMP_ROOT}/c32_grouped_step5000
LOCAL_CKPT=${LOCAL_CKPT_DIR}/step-5000.safetensors
LOCAL_TABLE=${LOCAL_CKPT_DIR}/step-5000.context_table.json
MODEL_LOCK=${SHARED_TMP_ROOT}/Wan2.2-TI2V-5B.lock
CKPT_LOCK=${SHARED_TMP_ROOT}/c32_grouped_step5000.lock
mkdir -p "$SHARED_TMP_ROOT" "$LOCAL_CKPT_DIR"

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    echo "[stage] populate shared model cache ${LOCAL_MODEL}"
    rm -rf "$LOCAL_MODEL"
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  else
    echo "[stage] reuse shared model cache ${LOCAL_MODEL}"
  fi
) 9>"$MODEL_LOCK"

(
  flock 8
  if [ ! -f "${LOCAL_CKPT}.copy_complete" ]; then
    echo "[stage] populate shared C32 ckpt cache ${LOCAL_CKPT_DIR}"
    rm -rf "$LOCAL_CKPT_DIR"
    mkdir -p "$LOCAL_CKPT_DIR"
    rsync -a "$C32_CKPT" "$LOCAL_CKPT"
    rsync -a "$C32_TABLE" "$LOCAL_TABLE"
    touch "${LOCAL_CKPT}.copy_complete"
  else
    echo "[stage] reuse shared C32 ckpt cache ${LOCAL_CKPT_DIR}"
  fi
) 8>"$CKPT_LOCK"

echo "[start] job=${SLURM_JOB_ID} host=$(hostname) output=${OUT_DIR}"
echo "[config] indices=${INDICES}"
echo "[config] inner_lr_schedule=0.60:10,0.30:10,0.10:10,0.03:10"
du -sh "$SHARED_TMP_ROOT" || true

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$C32_CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$META" \
  --ttt_support_same_as_query \
  --ttt_adapt_scope context \
  --ttt_initial_context_table_path "$LOCAL_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/c32_table_pca_with_mean_inner40_trajectory.svg" \
  --sample_indices "$INDICES" \
  --output_path "$RAW_DIR" \
  --baseline_pred_dir "$C32_LOOKUP_RAW" \
  --comparison_output_path "$OUT_DIR/gt_lookup_meaninner40_comparison_videos" \
  --stage2_inner_steps 40 \
  --stage2_inner_lr 0.05 \
  --stage2_inner_lr_schedule "0.60:10,0.30:10,0.10:10,0.03:10" \
  --stage2_inner_grad_clip 1.0 \
  --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 \
  --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260708

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "C32_table_lookup=$C32_LOOKUP_RAW" \
  --pred "C32_mean_inner40TTT=$RAW_DIR" \
  --output-dir "$CMP_DIR" \
  --indices "$INDICES" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

.venv/bin/python - <<PY
from pathlib import Path
import imageio.v2 as imageio
from PIL import Image, ImageDraw

cmp_dir = Path("${CMP_DIR}")
sheet_dir = Path("${SHEET_DIR}")
sheet_dir.mkdir(parents=True, exist_ok=True)
for mp4 in sorted(cmp_dir.glob("*.mp4")):
    reader = imageio.get_reader(str(mp4))
    frames = []
    try:
        n = reader.count_frames()
        for idx in [0, 10, 20, 30, 40]:
            idx = min(idx, n - 1)
            frame = reader.get_data(idx)[:, :, :3]
            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 90, 24), fill=(0, 0, 0))
            draw.text((5, 6), f"f={idx}", fill=(255, 255, 255))
            frames.append(image)
    finally:
        reader.close()
    w, h = frames[0].size
    sheet = Image.new("RGB", (w * len(frames), h), (255, 255, 255))
    for pos, image in enumerate(frames):
        sheet.paste(image, (pos * w, 0))
    dst = sheet_dir / f"{mp4.stem}_sheet.jpg"
    sheet.save(dst, quality=92)
    print(f"[sheet] {dst}", flush=True)
PY

find "$OUT_DIR" -maxdepth 3 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/videos.txt"
find "$SHEET_DIR" -maxdepth 1 -name '*.jpg' -printf '%p\n' | sort > "$OUT_DIR/sheets.txt"
echo "[summary] videos=$(wc -l < "$OUT_DIR/videos.txt") sheets=$(wc -l < "$OUT_DIR/sheets.txt") output=$OUT_DIR"

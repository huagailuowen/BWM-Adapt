#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=masslin-c32-eval
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

TRAIN_JOB=90515
TRAIN_OUT=outputs/mass20_linear_theory_distance_full61_c32_oldrandom_s1_${TRAIN_JOB}
CONFIG=configs/train/train_mass20_collision_linear_theory_distance_full61_curriculum_c32_old_random_stage1_4300.yaml
META=data/mass_collision_linear_theory_distance_bwm_full61_20260717/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass/libero_two_box_collision_9speed_20mass_linear_theory_distance_180eps_lerobot_2026-07-17_hai-machine

# action_id=4 at ten masses spanning the light, equal-mass, and heavy regimes.
SOURCES=80,82,84,86,88,90,92,94,96,99
ACTIVE=0.01,0.017025580278169805,0.02465330390471554,0.03297441074216784,0.042100748212671235,0.052171169671804685,0.06336054139967279,0.07589271610104259,0.09005971766464121,0.10625098812356376,0.1249995944935468,0.14705839565530937,0.17353221408716973,0.20612224394763617,0.24761607562255922,0.30298096844942934,0.38219477517298117,0.5094335846760929,0.7675998876361894,2.0

OUT_DIR=outputs/infer_mass20_linear_theory_distance_day1_c32_stage1_stage2_grid_${SLURM_JOB_ID}
STAGE1_RAW=${OUT_DIR}/stage1_raw
STAGE2_RAW=${OUT_DIR}/stage2_raw
SUPPORT_COMPARE=${OUT_DIR}/gt_stage1_stage2
TRANSFER_ROOT=${OUT_DIR}/same_mass_other_speeds
LOCAL_ROOT=/tmp/${USER}/mass20_day1_c32_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
mkdir -p "$OUT_DIR" "$STAGE1_RAW" "$STAGE2_RAW" "$SUPPORT_COMPARE" \
  "$TRANSFER_ROOT/raw" "$TRANSFER_ROOT/grids" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

CKPT=
TABLE=
while IFS= read -r candidate; do
  candidate_table=${candidate%.safetensors}.context_table.json
  if [ -f "$candidate_table" ]; then
    CKPT=$candidate
    TABLE=$candidate_table
    break
  fi
done < <(find "$TRAIN_OUT" -maxdepth 1 -type f -name 'step-*.safetensors' | sort -Vr)
if [ -z "$CKPT" ] || [ -z "$TABLE" ]; then
  echo "No paired model checkpoint and context table under $TRAIN_OUT" >&2
  exit 3
fi

LOCAL_CKPT=${LOCAL_ROOT}/$(basename "$CKPT")
LOCAL_TABLE=${LOCAL_ROOT}/$(basename "$TABLE")
rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=$TRAIN_JOB
checkpoint=$CKPT
context_table=$TABLE
config=$CONFIG
source_indices=$SOURCES
source_action_id=4
stage2_initial_context=active_table_mean
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
transfer_targets_per_source=8
EOF

.venv/bin/python - <<PY
import json
from pathlib import Path
indices = [int(value) for value in "$SOURCES".split(",")]
rows = [json.loads(line) for line in Path("$META").read_text().splitlines() if line.strip()]
out = Path("$OUT_DIR/support_selection.tsv")
with out.open("w") as handle:
    handle.write("sample_index\taction_id\ttarget_mass_kg\ttarget_mass_g\n")
    for index in indices:
        row = rows[index]
        handle.write(
            f"{index}\t{row['action_id']}\t{row['target_mass_kg']}\t{row['target_mass_g']}\n"
        )
PY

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

echo "[start] checkpoint=$CKPT table=$TABLE sources=$SOURCES output=$OUT_DIR"

.venv/bin/python scripts/infer.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" \
  --output_path "$STAGE1_RAW" \
  --sample_indices "$SOURCES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260719

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$META" \
  --ttt_support_same_as_query \
  --ttt_adapt_scope context \
  --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/full_table_context_trajectory.svg" \
  --sample_indices "$SOURCES" \
  --output_path "$STAGE2_RAW" \
  --comparison_output_path "$OUT_DIR/internal_comparisons_unused" \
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
  --seed 20260719

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Stage1_oracle_mass_Z=$STAGE1_RAW" \
  --pred "Stage2_mean_init_TTT=$STAGE2_RAW" \
  --output-dir "$SUPPORT_COMPARE" \
  --indices "$SOURCES" \
  --width 224 \
  --height 224 \
  --fps 20 \
  --quality 6

.venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
  --table-path "$LOCAL_TABLE" \
  --trajectory-path "$OUT_DIR/context_trajectory.jsonl" \
  --active-frictions "$ACTIVE" \
  --id-indices "$SOURCES" \
  --ood-indices "" \
  --output-svg "$OUT_DIR/active_mass_context_trajectory.svg" \
  --output-csv "$OUT_DIR/context_direction_summary.csv" \
  --parameter-label mass_kg \
  --title "Linear-theory-distance Mass C32: training-time Z table and inference-time trajectories"

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --source_indices "$SOURCES" \
  --targets_per_source 8 \
  --parameter_label mass_kg \
  --raw_output_path "$TRANSFER_ROOT/raw" \
  --grid_output_path "$TRANSFER_ROOT/grids" \
  --plan_output_path "$TRANSFER_ROOT/transfer_plan.json" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps 20 \
  --quality 6 \
  --seed 20260719

for path in "$TRANSFER_ROOT"/grids/*_2x5_gt_transfer.mp4; do
  [ -e "$path" ] || continue
  base=$(basename "$path")
  renamed=${base/_2x5_/_2x8_}
  mv "$path" "$TRANSFER_ROOT/grids/ID_${renamed/_mu/_masskg}"
done

find "$SUPPORT_COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/support_videos.txt"
find "$TRANSFER_ROOT/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_grid_videos.txt"
find "$TRANSFER_ROOT/raw" -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_raw_videos.txt"
echo "[summary] supports=$(wc -l < "$OUT_DIR/support_videos.txt") grids=$(wc -l < "$OUT_DIR/transfer_grid_videos.txt") transfers=$(wc -l < "$OUT_DIR/transfer_raw_videos.txt") output=$OUT_DIR"

#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=massfric-c32-eval
#SBATCH -p yejin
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

TRAIN_JOB=90527
TRAIN_OUT=outputs/mass_friction100_joint_full61_c32_oldrandom_s1_${TRAIN_JOB}
CONFIG=configs/train/train_mass_friction100_joint_full61_curriculum_c32_old_random_stage1_20300.yaml
META=data/mass_friction_joint100_bwm_full61_20260718/train.jsonl
ENV_TABLE=data/mass_friction_joint100_bwm_full61_20260718/environment_table.json
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass-fric/libero_two_box_mass_friction_balanced100env_9action_900eps_lerobot_2026-07-18_hai-machine
ACTIVE_IDS=0,25,50,74,99,38,62,13,86,44,56,32,68,19,80,7,92,47,53,41

OUT_DIR=outputs/infer_mass_friction100_day1_c32_stage1_stage2_grid_${SLURM_JOB_ID}
STAGE1_RAW=${OUT_DIR}/stage1_raw
STAGE2_RAW=${OUT_DIR}/stage2_raw
COMPARE=${OUT_DIR}/gt_stage1_stage2
TRANSFER_ROOT=${OUT_DIR}/same_environment_other_actions
LOCAL_ROOT=/tmp/${USER}/mass_friction100_day1_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
mkdir -p "$OUT_DIR" "$STAGE1_RAW" "$STAGE2_RAW" "$COMPARE" \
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
  echo "No paired checkpoint and context table under $TRAIN_OUT" >&2
  exit 3
fi

SOURCES=$(.venv/bin/python - <<PY
import json
from pathlib import Path
active = [int(value) for value in "$ACTIVE_IDS".split(",")]
rows = [json.loads(line) for line in Path("$META").read_text().splitlines() if line.strip()]
by_key = {(int(row["environment_group_id"]), int(row["action_id"])): index for index, row in enumerate(rows)}
print(",".join(str(by_key[(group_id, 4)]) for group_id in active))
PY
)

LOCAL_CKPT=${LOCAL_ROOT}/$(basename "$CKPT")
LOCAL_TABLE=${LOCAL_ROOT}/$(basename "$TABLE")
rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=$TRAIN_JOB
checkpoint=$CKPT
context_table=$TABLE
active_environment_ids=$ACTIVE_IDS
source_indices=$SOURCES
source_action_id=4
stage2_initial_context=full_table_mean
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
color_hue=target_table_friction_mu_blue_to_red_rank
color_lightness=target_mass_kg_dark_to_bright_rank
EOF

.venv/bin/python - <<PY
import json
from pathlib import Path
indices = [int(value) for value in "$SOURCES".split(",")]
rows = [json.loads(line) for line in Path("$META").read_text().splitlines() if line.strip()]
with Path("$OUT_DIR/support_selection.tsv").open("w") as handle:
    handle.write("sample_index\tenvironment_group_id\ttarget_mass_kg\ttarget_table_friction_mu\taction_id\n")
    for index in indices:
        row = rows[index]
        handle.write(f"{index}\t{row['environment_group_id']}\t{row['target_mass_kg']}\t{row['target_table_friction_mu']}\t{row['action_id']}\n")
PY

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  fi
) 9>"$MODEL_LOCK"

echo "[start] checkpoint=$CKPT table=$TABLE active=$ACTIVE_IDS sources=$SOURCES output=$OUT_DIR"

.venv/bin/python scripts/infer.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" --output_path "$STAGE1_RAW" \
  --sample_indices "$SOURCES" --num_inference_steps 25 --cfg_scale 1 \
  --fps 20 --quality 6 --seed 20260719

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" --support_metadata_path "$META" \
  --ttt_support_same_as_query --ttt_adapt_scope context --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_TABLE" --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/internal_full_table_context_trajectory.svg" \
  --sample_indices "$SOURCES" --output_path "$STAGE2_RAW" \
  --comparison_output_path "$OUT_DIR/internal_comparisons_unused" \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260719

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage1_oracle_joint_Z=$STAGE1_RAW" --pred "Stage2_mean_init_TTT=$STAGE2_RAW" \
  --output-dir "$COMPARE" --indices "$SOURCES" \
  --width 224 --height 224 --fps 20 --quality 6

.venv/bin/python scripts/analyze_joint_context_trajectory_pca.py \
  --table-path "$LOCAL_TABLE" --trajectory-path "$OUT_DIR/context_trajectory.jsonl" \
  --environment-table-path "$ENV_TABLE" --active-environment-ids "$ACTIVE_IDS" \
  --output-svg "$OUT_DIR/active_joint_context_trajectory.svg" \
  --output-csv "$OUT_DIR/joint_context_direction_summary.csv" \
  --title "Joint mass-friction C32: training-time table and inference-time trajectories"

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$OUT_DIR/context_trajectory.jsonl" --source_indices "$SOURCES" \
  --targets_per_source 8 --parameter_label env_id \
  --condition_fields target_mass_kg,target_table_friction_mu \
  --raw_output_path "$TRANSFER_ROOT/raw" --grid_output_path "$TRANSFER_ROOT/grids" \
  --plan_output_path "$TRANSFER_ROOT/transfer_plan.json" --skip_existing \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260719

for path in "$TRANSFER_ROOT"/grids/*_2x5_gt_transfer.mp4; do
  [ -e "$path" ] || continue
  base=$(basename "$path")
  renamed=${base/_2x5_/_2x8_}
  mv "$path" "$TRANSFER_ROOT/grids/${renamed/_mu/_env}"
done

find "$COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
find "$TRANSFER_ROOT/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_grid_videos.txt"
find "$TRANSFER_ROOT/raw" -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/transfer_raw_videos.txt"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") grids=$(wc -l < "$OUT_DIR/transfer_grid_videos.txt") transfers=$(wc -l < "$OUT_DIR/transfer_raw_videos.txt") output=$OUT_DIR"

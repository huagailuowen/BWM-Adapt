#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=mf9175-w135-eval
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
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

CONFIG=configs/train/train_mass_friction100_joint_full61_curriculum_c32_old_random_4gpu_4env6action_add12_newlr009_stage1_9300.yaml
CKPT=outputs/mass_friction100_from_step7172_fixed84_c32_weighted135_4h200_pergpu5e6a_alt200_98793/step-9175.safetensors
TABLE=outputs/mass_friction100_from_step7172_fixed84_c32_weighted135_4h200_pergpu5e6a_alt200_98793/step-9175.context_table.json
META=data/mass_friction_joint100_bwm_full61_20260718/train.jsonl
ENV_TABLE=data/mass_friction_joint100_bwm_full61_20260718/environment_table.json
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass-fric/libero_two_box_mass_friction_balanced100env_9action_900eps_lerobot_2026-07-18_hai-machine

ACTIVE_IDS=0,9,18,27,36,45,54,63,72,81,90,99,49,41,58,32,67,23,76,14,85,5,94,51,47,43,56,39,60,34,65,30,69,25,74,21,78,16,83,12,87,7,92,3,96,50,48,52,46,53,44,55,42,57,40,59,38,61,37,62,35,64,33,66,31,68,29,70,28,71,26,73,24,75,22,77,20,79,19,80,17,82,15,84
STANDARD_ENV_IDS=39,21,0,18,9,41,58,51,48,45
ID_TRANSFER_ENV_IDS=39,21,0
OOD_ENV_IDS=1,86,98

OUT_DIR=outputs/infer_mass_friction100_weighted135_step9175_stage1_stage2_id3_ood3_${SLURM_JOB_ID}
STAGE1_RAW=${OUT_DIR}/stage1_raw
STAGE2_RAW=${OUT_DIR}/stage2_raw
STANDARD_COMPARE=${OUT_DIR}/standard10_gt_stage1_stage2
OOD_COMPARE=${OUT_DIR}/ood3_gt_stage2
ID_TRANSFER=${OUT_DIR}/id3_same_environment_other_actions
OOD_TRANSFER=${OUT_DIR}/ood3_same_environment_other_actions
LOCAL_ROOT=/tmp/${USER}/mass_friction100_weighted135_step9175_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
mkdir -p "$OUT_DIR" "$STAGE1_RAW" "$STAGE2_RAW" "$STANDARD_COMPARE" "$OOD_COMPARE" \
  "$ID_TRANSFER/raw" "$ID_TRANSFER/grids" "$OOD_TRANSFER/raw" "$OOD_TRANSFER/grids" \
  "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

eval "$(.venv/bin/python - <<PY
import json
from pathlib import Path
rows = [json.loads(line) for line in Path("$META").read_text().splitlines() if line.strip()]
by_key = {(int(row["environment_group_id"]), int(row["action_id"])): index for index, row in enumerate(rows)}
def indices(raw):
    return ",".join(str(by_key[(int(group_id), 4)]) for group_id in raw.split(","))
print(f'STANDARD_SOURCES={indices("$STANDARD_ENV_IDS")}')
print(f'ID_TRANSFER_SOURCES={indices("$ID_TRANSFER_ENV_IDS")}')
print(f'OOD_SOURCES={indices("$OOD_ENV_IDS")}')
PY
)"
ALL_SOURCES=${STANDARD_SOURCES},${OOD_SOURCES}

LOCAL_CKPT=${LOCAL_ROOT}/step-9175.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-9175.context_table.json
LOCAL_ACTIVE_TABLE=${LOCAL_ROOT}/step-9175.active84.context_table.json
rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

.venv/bin/python - <<PY
import json
from pathlib import Path
active = {int(value) for value in "$ACTIVE_IDS".split(",")}
data = json.loads(Path("$LOCAL_TABLE").read_text())
data["records"] = [
    record for record in data["records"]
    if int(round(float(record["friction_mu"]))) in active
]
Path("$LOCAL_ACTIVE_TABLE").write_text(json.dumps(data, indent=2) + "\n")
PY

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_checkpoint=$CKPT
training_context_table=$TABLE
training_variant=weighted_action_sampling_1.35_and_model_adam_reset
active_environment_ids=$ACTIVE_IDS
standard_environment_ids=$STANDARD_ENV_IDS
standard_source_indices=$STANDARD_SOURCES
id_transfer_environment_ids=$ID_TRANSFER_ENV_IDS
id_transfer_source_indices=$ID_TRANSFER_SOURCES
ood_environment_ids=$OOD_ENV_IDS
ood_source_indices=$OOD_SOURCES
support_action_id=4
stage2_initial_context=active84_table_mean
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
EOF

.venv/bin/python - <<PY
import json
from pathlib import Path
standard = {int(value): "standard_id" for value in "$STANDARD_SOURCES".split(",")}
id_transfer = {int(value): "id_transfer" for value in "$ID_TRANSFER_SOURCES".split(",")}
ood = {int(value): "ood_transfer" for value in "$OOD_SOURCES".split(",")}
rows = [json.loads(line) for line in Path("$META").read_text().splitlines() if line.strip()]
with Path("$OUT_DIR/support_selection.tsv").open("w") as handle:
    handle.write("sample_index\tdomain\tenvironment_group_id\ttarget_mass_kg\ttarget_table_friction_mu\taction_id\n")
    for index in [*standard, *ood]:
        row = rows[index]
        labels = [standard.get(index), id_transfer.get(index), ood.get(index)]
        domain = "+".join(label for label in labels if label)
        handle.write(f"{index}\t{domain}\t{row['environment_group_id']}\t{row['target_mass_kg']}\t{row['target_table_friction_mu']}\t{row['action_id']}\n")
PY

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  fi
) 9>"$MODEL_LOCK"

echo "[start] checkpoint=$CKPT standard=$STANDARD_SOURCES id_transfer=$ID_TRANSFER_SOURCES ood=$OOD_SOURCES output=$OUT_DIR"

.venv/bin/python scripts/infer.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" --output_path "$STAGE1_RAW" \
  --sample_indices "$STANDARD_SOURCES" --num_inference_steps 25 --cfg_scale 1 \
  --fps 20 --quality 6 --seed 20260720

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" --support_metadata_path "$META" \
  --ttt_support_same_as_query --ttt_adapt_scope context --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_ACTIVE_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/internal_full_table_context_trajectory.svg" \
  --sample_indices "$ALL_SOURCES" --output_path "$STAGE2_RAW" \
  --comparison_output_path "$OUT_DIR/internal_comparisons_unused" \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260720

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage1_oracle_joint_Z=$STAGE1_RAW" --pred "Stage2_active_mean_TTT=$STAGE2_RAW" \
  --output-dir "$STANDARD_COMPARE" --indices "$STANDARD_SOURCES" \
  --width 224 --height 224 --fps 20 --quality 6

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage2_active_mean_TTT=$STAGE2_RAW" \
  --output-dir "$OOD_COMPARE" --indices "$OOD_SOURCES" \
  --width 224 --height 224 --fps 20 --quality 6

.venv/bin/python scripts/analyze_joint_context_trajectory_pca.py \
  --table-path "$LOCAL_TABLE" --trajectory-path "$OUT_DIR/context_trajectory.jsonl" \
  --environment-table-path "$ENV_TABLE" --active-environment-ids "$ACTIVE_IDS" \
  --id-indices "$STANDARD_SOURCES" --ood-indices "$OOD_SOURCES" \
  --output-svg "$OUT_DIR/active84_joint_context_stage2_trajectory.svg" \
  --output-csv "$OUT_DIR/joint_context_direction_summary.csv" \
  --title "Mass-friction weighted-1.35 C32 step 9175: training-time table and Stage2 trajectories"

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$OUT_DIR/context_trajectory.jsonl" --source_indices "$ID_TRANSFER_SOURCES" \
  --targets_per_source 8 --parameter_label env_id \
  --condition_fields target_mass_kg,target_table_friction_mu \
  --raw_output_path "$ID_TRANSFER/raw" --grid_output_path "$ID_TRANSFER/grids" \
  --plan_output_path "$ID_TRANSFER/transfer_plan.json" --skip_existing \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260720

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --trajectory_path "$OUT_DIR/context_trajectory.jsonl" --source_indices "$OOD_SOURCES" \
  --targets_per_source 8 --parameter_label env_id \
  --condition_fields target_mass_kg,target_table_friction_mu \
  --raw_output_path "$OOD_TRANSFER/raw" --grid_output_path "$OOD_TRANSFER/grids" \
  --plan_output_path "$OOD_TRANSFER/transfer_plan.json" --skip_existing \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260720

for root in "$ID_TRANSFER" "$OOD_TRANSFER"; do
  for path in "$root"/grids/*_2x5_gt_transfer.mp4; do
    [ -e "$path" ] || continue
    base=$(basename "$path")
    renamed=${base/_2x5_/_2x8_}
    mv "$path" "$root/grids/${renamed/_mu/_env}"
  done
done

find "$STANDARD_COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/standard10_videos.txt"
find "$OOD_COMPARE" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/ood3_videos.txt"
find "$ID_TRANSFER/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/id3_grid_videos.txt"
find "$OOD_TRANSFER/grids" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/ood3_grid_videos.txt"
echo "[summary] standard=$(wc -l < "$OUT_DIR/standard10_videos.txt") ood=$(wc -l < "$OUT_DIR/ood3_videos.txt") id_grids=$(wc -l < "$OUT_DIR/id3_grid_videos.txt") ood_grids=$(wc -l < "$OUT_DIR/ood3_grid_videos.txt") output=$OUT_DIR"

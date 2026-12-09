#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=mf9175-e30-r2
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --nodelist=haic-hgx-4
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
EXCLUDED_STANDARD_IDS=39,21,0,18,9,41,58,51,48,45

OUT_DIR=outputs/infer_mass_friction100_weighted135_step9175_extra30_5x6_${SLURM_JOB_ID}
STAGE1_RAW=${OUT_DIR}/stage1_raw
STAGE2_RAW=${OUT_DIR}/stage2_raw
INDIVIDUAL=${OUT_DIR}/individual30_gt_stage1_stage2
FINAL=${OUT_DIR}/final_5videos_6groups_each
LOCAL_ROOT=/tmp/${USER}/mass_friction100_weighted135_step9175_extra30_99375
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
LOCAL_CKPT=${LOCAL_ROOT}/step-9175.safetensors
LOCAL_TABLE=${LOCAL_ROOT}/step-9175.context_table.json
LOCAL_ACTIVE_TABLE=${LOCAL_ROOT}/step-9175.active84.context_table.json

mkdir -p "$OUT_DIR" "$STAGE1_RAW" "$STAGE2_RAW" "$INDIVIDUAL" "$FINAL" \
  "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

eval "$(.venv/bin/python - <<PY
import json
import math
from pathlib import Path

active = [int(value) for value in "$ACTIVE_IDS".split(",")]
excluded = {int(value) for value in "$EXCLUDED_STANDARD_IDS".split(",")}
metadata = [json.loads(line) for line in Path("$META").read_text().splitlines() if line.strip()]
by_key = {
    (int(row["environment_group_id"]), int(row["action_id"])): index
    for index, row in enumerate(metadata)
}
environment_data = json.loads(Path("$ENV_TABLE").read_text())["records"]
environments = {int(row["environment_group_id"]): row for row in environment_data}

log_mass = {group_id: math.log10(float(environments[group_id]["target_mass_kg"])) for group_id in active}
log_friction = {
    group_id: math.log10(float(environments[group_id]["target_table_friction_mu"]))
    for group_id in active
}
mass_min, mass_max = min(log_mass.values()), max(log_mass.values())
friction_min, friction_max = min(log_friction.values()), max(log_friction.values())
features = {
    group_id: (
        (log_mass[group_id] - mass_min) / (mass_max - mass_min),
        (log_friction[group_id] - friction_min) / (friction_max - friction_min),
    )
    for group_id in active
}

candidates = [group_id for group_id in active if group_id not in excluded]
selected = []
while len(selected) < 30:
    if not selected:
        next_group = max(
            candidates,
            key=lambda group_id: (
                (features[group_id][0] - 0.5) ** 2 + (features[group_id][1] - 0.5) ** 2,
                -group_id,
            ),
        )
    else:
        next_group = max(
            (group_id for group_id in candidates if group_id not in selected),
            key=lambda group_id: (
                min(
                    (features[group_id][0] - features[chosen][0]) ** 2
                    + (features[group_id][1] - features[chosen][1]) ** 2
                    for chosen in selected
                ),
                -group_id,
            ),
        )
    selected.append(next_group)

rows = []
for index, group_id in enumerate(selected):
    action_id = (7 * index + 2) % 9
    sample_index = by_key[(group_id, action_id)]
    env = environments[group_id]
    rows.append(
        (
            index // 6 + 1,
            index % 6 + 1,
            sample_index,
            group_id,
            action_id,
            float(env["target_mass_kg"]),
            float(env["target_table_friction_mu"]),
        )
    )

with Path("$OUT_DIR/selection_30.tsv").open("w") as handle:
    handle.write("final_video\tslot\tsample_index\tenvironment_group_id\taction_id\ttarget_mass_kg\ttarget_table_friction_mu\n")
    for row in rows:
        handle.write("\t".join(str(value) for value in row) + "\n")
print("SOURCES=" + ",".join(str(row[2]) for row in rows))
PY
)"

(
  flock 9
  if [ ! -f "${LOCAL_MODEL}/.copy_complete" ]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "${LOCAL_MODEL}/.copy_complete"
  fi
) 9>"$MODEL_LOCK"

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
source_job_id=98793
case_count=30
excluded_original_standard_environment_ids=$EXCLUDED_STANDARD_IDS
selection=log_mass_log_friction_farthest_point_active_environments
actions=balanced_0_through_8
stage2_initial_context=active84_table_mean
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
final_layout=5_videos_x_6_groups_each_3_columns_x_2_rows
EOF

echo "[start] checkpoint=$CKPT sources=$SOURCES output=$OUT_DIR"

.venv/bin/python scripts/infer.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" --output_path "$STAGE1_RAW" \
  --sample_indices "$SOURCES" --num_inference_steps 25 --cfg_scale 1 \
  --fps 20 --quality 6 --seed 20260720

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" --model_paths "$LOCAL_MODEL" --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" --support_metadata_path "$META" \
  --ttt_support_same_as_query --ttt_adapt_scope context --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_ACTIVE_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/internal_context_trajectory.svg" \
  --sample_indices "$SOURCES" --output_path "$STAGE2_RAW" \
  --comparison_output_path "$OUT_DIR/internal_comparisons_unused" \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260720

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage1_oracle_joint_Z=$STAGE1_RAW" \
  --pred "Stage2_active_mean_TTT=$STAGE2_RAW" \
  --output-dir "$INDIVIDUAL" --indices "$SOURCES" \
  --width 224 --height 224 --fps 20 --quality 6

IFS=',' read -r -a SOURCE_ARRAY <<< "$SOURCES"
VIDEOS=()
for source in "${SOURCE_ARRAY[@]}"; do
  padded=$(printf '%04d' "$source")
  matches=("$INDIVIDUAL"/sample"${padded}"_*.mp4)
  if [ "${#matches[@]}" -ne 1 ] || [ ! -f "${matches[0]}" ]; then
    echo "Expected exactly one comparison for sample $source" >&2
    exit 10
  fi
  VIDEOS+=("${matches[0]}")
done
if [ "${#VIDEOS[@]}" -ne 30 ]; then
  echo "Expected 30 individual comparisons, got ${#VIDEOS[@]}" >&2
  exit 11
fi

FFMPEG=$(.venv/bin/python - <<'PY'
import imageio_ffmpeg
print(imageio_ffmpeg.get_ffmpeg_exe())
PY
)

for batch in 0 1 2 3 4; do
  start=$((batch * 6))
  output=$(printf '%s/comparison_batch_%02d_6groups_gt_stage1_stage2.mp4' "$FINAL" $((batch + 1)))
  "$FFMPEG" -y \
    -i "${VIDEOS[$start]}" -i "${VIDEOS[$((start+1))]}" -i "${VIDEOS[$((start+2))]}" \
    -i "${VIDEOS[$((start+3))]}" -i "${VIDEOS[$((start+4))]}" -i "${VIDEOS[$((start+5))]}" \
    -filter_complex \
    "[0:v]setpts=PTS-STARTPTS[v0];[1:v]setpts=PTS-STARTPTS[v1];[2:v]setpts=PTS-STARTPTS[v2];[3:v]setpts=PTS-STARTPTS[v3];[4:v]setpts=PTS-STARTPTS[v4];[5:v]setpts=PTS-STARTPTS[v5];[v0][v1][v2]hstack=inputs=3[top];[v3][v4][v5]hstack=inputs=3[bottom];[top][bottom]vstack=inputs=2[v]" \
    -map "[v]" -an -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p \
    -r 20 -movflags +faststart "$output"
done

find "$FINAL" -maxdepth 1 -type f -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/final_5videos.txt"
echo "[summary] individual=${#VIDEOS[@]} final=$(wc -l < "$OUT_DIR/final_5videos.txt") output=$OUT_DIR"

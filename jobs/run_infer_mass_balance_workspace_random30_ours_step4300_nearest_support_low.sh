#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=mb-ours4300-near
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=220G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

TRAIN_OUT=outputs/mass_balance_workspace_random_30ratio_train20_mainview_4env8chunk_c32_oldrandom_stage1_4300_118346
CONFIG=configs/train/train_mass_balance_workspace_random_30ratio_train20_mainview_4env8chunk_stride2_curriculum_c32_old_random_stage1_4300.yaml
TRAIN_META=data/mass_balance_workspace_random_30ratio_train20_mainview_stride2_41f_20260902/train.jsonl
META=results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_k1_dense15_v1/protocol/combined_train_test.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass_balance/libero_mass_balance_workspace_random_30ratio_15support_450eps_combined_train20_test10_nominal_z_absolute_eef_lerobot_2026-09-02_hai-machine
CKPT=$TRAIN_OUT/step-4300.safetensors
TABLE=$TRAIN_OUT/step-4300.context_table.json
MANIFEST=results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_k1_nearest_unbalanced_support_dense15_v1/methods/ttt_kqv/step_1673/seed_20260902/input_support_query_manifest.json
METRIC_CONFIG=configs/evaluation/action_tasks/ours/mass_balance_workspace_random30_step4300_id5_ood5_k1_nearest_unbalanced_support_dense15_v1.yaml
ROOT=results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_k1_nearest_unbalanced_support_dense15_v1/methods/ours/step_4300/seed_20260902
PROTOCOL=$ROOT/protocol
TRANSFER=$ROOT/transfer

for required in "$CKPT" "$TABLE" "$TRAIN_META" "$META" "$MANIFEST" "$METRIC_CONFIG"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 3; }
done
mkdir -p "$ROOT/support_stage2" "$ROOT/internal_comparisons_unused" "$PROTOCOL" \
  "$TRANSFER/raw" "$TRANSFER/grids/id" "$TRANSFER/grids/ood" logs/methods

.venv/bin/python - "$MANIFEST" "$TRAIN_META" "$PROTOCOL" <<'PY'
import json
import os
import sys
from pathlib import Path

manifest_path, train_path, protocol_root = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
train_rows = [json.loads(line) for line in train_path.read_text().splitlines() if line.strip()]
sources = [int(row["support_indices"][0]) for row in manifest]
targets = [f"{source}:" + ",".join(map(str, row["query_indices"])) for source, row in zip(sources, manifest)]
id_sources = [source for source, row in zip(sources, manifest) if row["domain"] == "id"]
ood_sources = [source for source, row in zip(sources, manifest) if row["domain"] == "ood"]
active = sorted({float(row["friction_mu"]) for row in train_rows})

def atomic_write(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)

atomic_write(protocol_root / "source_indices.txt", ",".join(map(str, sources)) + "\n")
atomic_write(protocol_root / "id_source_indices.txt", ",".join(map(str, id_sources)) + "\n")
atomic_write(protocol_root / "ood_source_indices.txt", ",".join(map(str, ood_sources)) + "\n")
atomic_write(protocol_root / "target_mapping.txt", ";".join(targets) + "\n")
atomic_write(protocol_root / "active_ratios.txt", ",".join(map(str, active)) + "\n")
atomic_write(protocol_root / "input_support_query_manifest.json", json.dumps(manifest, indent=2) + "\n")
atomic_write(protocol_root / "protocol.json", json.dumps({
    "version": 1,
    "task": "mass_balance",
    "dataset": "workspace_random_30ratio_noleak",
    "method": "ours",
    "checkpoint_step": 4300,
    "support_query_manifest": str(manifest_path),
    "support_size": 1,
    "query_count_per_environment": 14,
    "stage2": {
        "context_dtype": "float32",
        "steps": 40,
        "learning_rate_schedule": "3.0:10,1.5:10,0.5:10,0.15:10",
        "gradient_clip": 1.0,
        "regularization_weight": 0.001,
        "clamp": [0.0, 1.0],
    },
}, indent=2) + "\n")
PY

SOURCES=$(tr -d '\n' < "$PROTOCOL/source_indices.txt")
ID_SOURCES=$(tr -d '\n' < "$PROTOCOL/id_source_indices.txt")
OOD_SOURCES=$(tr -d '\n' < "$PROTOCOL/ood_source_indices.txt")
TARGETS=$(tr -d '\n' < "$PROTOCOL/target_mapping.txt")
ACTIVE=$(tr -d '\n' < "$PROTOCOL/active_ratios.txt")

SHARED=/tmp/$USER/bwm_shared_cache
MODEL=$SHARED/Wan2.2-TI2V-5B
LOCAL_CKPT=$SHARED/trained_ckpts/mass-balance-workspace-random30-ours-step4300.safetensors
LOCAL_TABLE=$SHARED/trained_ckpts/mass-balance-workspace-random30-ours-step4300.context_table.json
mkdir -p "$MODEL" "$SHARED/trained_ckpts"
(
  flock 9
  if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then
    rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"
    touch "$MODEL/.copy_complete"
  fi
) 9>"$SHARED/Wan2.2-TI2V-5B.lock"
(
  flock 8
  if [[ ! -s "$LOCAL_CKPT" ]]; then rsync -a "$CKPT" "$LOCAL_CKPT"; fi
  if [[ ! -s "$LOCAL_TABLE" ]]; then rsync -a "$TABLE" "$LOCAL_TABLE"; fi
) 8>"$SHARED/trained_ckpts/mass-balance-workspace-random30-ours-step4300.lock"

if [[ ! -e "$ROOT/inference.complete" ]]; then
  .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$CONFIG" --model_paths "$MODEL" --ckpt_path "$LOCAL_CKPT" \
    --dataset_metadata_path "$META" --dataset_base_path "$BASE" \
    --stage2_ckpt_path "$LOCAL_CKPT" --support_metadata_path "$META" \
    --ttt_support_same_as_query --ttt_adapt_scope context --ttt_context_fp32 \
    --ttt_initial_context_table_path "$LOCAL_TABLE" --ttt_context_table_path "$LOCAL_TABLE" \
    --ttt_context_active_values "$ACTIVE" \
    --ttt_context_trajectory_path "$ROOT/context_trajectory.jsonl" \
    --ttt_context_pca_output_path "$ROOT/context_trajectory_pca.svg" \
    --resume_context_trajectory --skip_existing \
    --sample_indices "$SOURCES" --output_path "$ROOT/support_stage2" \
    --comparison_output_path "$ROOT/internal_comparisons_unused" \
    --ttt_transfer_targets_by_source "$TARGETS" \
    --ttt_transfer_output_path "$TRANSFER/raw" \
    --ttt_transfer_plan_output_path "$TRANSFER/transfer_plan.json" \
    --ttt_transfer_skip_existing \
    --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
    --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
    --num_inference_steps 25 --cfg_scale 1 --fps 10 --quality 6 --seed 20260902
  touch "$ROOT/inference.complete"
fi

.venv/bin/python - "$TRANSFER/transfer_plan.json" "$MANIFEST" <<'PY'
import json
import sys
from pathlib import Path

plan_path, manifest_path = map(Path, sys.argv[1:])
plan = json.loads(plan_path.read_text())
manifest = json.loads(manifest_path.read_text())
domains = {int(row["support_indices"][0]): row["domain"] for row in manifest}
for environment in plan:
    source = int(environment["source_index"])
    environment["domain"] = domains[source]
    environment.setdefault("support_indices", [source])
plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
for domain in ("id", "ood"):
    plan_path.with_name(f"transfer_plan_{domain}.json").write_text(
        json.dumps([row for row in plan if row["domain"] == domain], indent=2, sort_keys=True) + "\n"
    )
PY

.venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
  --table-path "$LOCAL_TABLE" --trajectory-path "$ROOT/context_trajectory.jsonl" \
  --active-frictions "$ACTIVE" --id-indices "$ID_SOURCES" --ood-indices "$OOD_SOURCES" \
  --output-svg "$ROOT/active_mass_ratio_context_trajectory.svg" \
  --output-csv "$ROOT/context_direction_summary.csv" --parameter-label mass_ratio \
  --title "Workspace-random no-leak mass balance: Ours step-4300"

for DOMAIN in id ood; do
  .venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
    --metadata-path "$META" --dataset-root "$BASE" \
    --transfer-plan "$TRANSFER/transfer_plan_${DOMAIN}.json" \
    --prediction-root "$TRANSFER/raw" --output-dir "$TRANSFER/grids/${DOMAIN}" \
    --width 224 --height 224 --fps 10 --quality 6 --columns 5 --support-size 1 \
    --prediction-label "Ours K1 ${DOMAIN^^}"
done

.venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py --config "$METRIC_CONFIG"
.venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
  --config "$METRIC_CONFIG" --lpips --lpips-net alex --lpips-device cuda --lpips-batch-size 8
printf '%s\n' "$CKPT" > "$ROOT/source_checkpoint.txt"
touch "$ROOT/complete"
echo "[done] $ROOT"

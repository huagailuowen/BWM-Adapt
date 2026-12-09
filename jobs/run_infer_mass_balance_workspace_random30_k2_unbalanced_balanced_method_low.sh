#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=mb-k2-unbal-bal
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=300G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
: "${METHOD:?Submit with --export=ALL,METHOD=ours|dinov2|ttt_kqv|standard_pooled_wm|lora_tta}"
PREDICT_SUPPORT_ACTIONS=${PREDICT_SUPPORT_ACTIONS:-0}
SOURCE_FILTER=${SOURCE_FILTER:-}
BALANCED_ACTION_OVERRIDES=${BALANCED_ACTION_OVERRIDES:-}
case "$METHOD" in
  ours|dinov2|ttt_kqv|standard_pooled_wm|lora_tta) ;;
  *) echo "[fatal] unsupported METHOD=$METHOD" >&2; exit 2 ;;
esac
if [[ "$PREDICT_SUPPORT_ACTIONS" == 1 && "$METHOD" != ours ]]; then
  echo "[fatal] PREDICT_SUPPORT_ACTIONS=1 currently supports METHOD=ours only" >&2
  exit 2
fi

export PYTHONPATH="$REPO"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true

META=results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_k1_dense15_v1/protocol/combined_train_test.jsonl
K1_MANIFEST=results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_k1_nearest_unbalanced_support_dense15_v1/methods/ttt_kqv/step_1673/seed_20260902/input_support_query_manifest.json
K1_CANDIDATES=results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_k1_dense15_v1/methods/ours/step_4300/seed_20260902/action_evaluation/candidate_outcomes.jsonl
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass_balance/libero_mass_balance_workspace_random_30ratio_15support_450eps_combined_train20_test10_nominal_z_absolute_eef_lerobot_2026-09-02_hai-machine
RESULT_ROOT=${RESULT_ROOT:-results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_k2_nearest_unbalanced_plus_balanced_dense15_v1}
PROTOCOL=$RESULT_ROOT/protocol
MANIFEST=$PROTOCOL/input_support_query_manifest.json
SUPPORT_META=$PROTOCOL/support_metadata.jsonl

mkdir -p "$PROTOCOL" logs/methods
(
  flock 9
  if [[ ! -s "$MANIFEST" || ! -s "$SUPPORT_META" ]]; then
    PREPARE_ARGS=(
      scripts/evaluation/prepare_mass_balance_k2_unbalanced_balanced_manifest.py
      --metadata "$META" --candidate-outcomes "$K1_CANDIDATES" \
      --k1-manifest "$K1_MANIFEST" --output-dir "$PROTOCOL"
    )
    [[ -n "$SOURCE_FILTER" ]] && PREPARE_ARGS+=(--source-indices "$SOURCE_FILTER")
    [[ -n "$BALANCED_ACTION_OVERRIDES" ]] && \
      PREPARE_ARGS+=(--balanced-action-overrides "$BALANCED_ACTION_OVERRIDES")
    .venv/bin/python "${PREPARE_ARGS[@]}"
  fi
) 9>"$PROTOCOL/.prepare.lock"

for required in "$META" "$MANIFEST" "$SUPPORT_META"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 3; }
done

mapfile -t INDEX_LISTS < <(
  .venv/bin/python - "$MANIFEST" <<'PY'
import json
import sys
rows = json.load(open(sys.argv[1], encoding="utf-8"))
print(",".join(str(row["source_index"]) for row in rows))
print(",".join(str(index) for row in rows for index in row["support_indices"]))
print(",".join(str(index) for row in rows for index in row["query_indices"]))
print(";".join(f'{row["source_index"]}:' + ",".join(map(str, row["query_indices"])) for row in rows))
PY
)
SOURCES=${INDEX_LISTS[0]}
SUPPORTS=${INDEX_LISTS[1]}
QUERIES=${INDEX_LISTS[2]}
TARGETS=${INDEX_LISTS[3]}
if [[ "$PREDICT_SUPPORT_ACTIONS" == 1 ]]; then
  TARGETS=$(
    .venv/bin/python - "$MANIFEST" <<'PY'
import json
import sys
rows = json.load(open(sys.argv[1], encoding="utf-8"))
print(";".join(
    f'{row["source_index"]}:' + ",".join(
        map(str, dict.fromkeys([*row["support_indices"], *row["query_indices"]]))
    )
    for row in rows
))
PY
  )
fi

case "$METHOD" in
  ours)
    METHOD_NAME=ours
    OUT=$RESULT_ROOT/methods/ours/step_4300/seed_20260902
    ;;
  dinov2)
    METHOD_NAME=dinov2_concat_mlp_pool2
    OUT=$RESULT_ROOT/methods/dinov2_concat_mlp_pool2/step_4500/seed_20260902
    ;;
  ttt_kqv)
    METHOD_NAME=ttt_kqv
    OUT=$RESULT_ROOT/methods/ttt_kqv/step_1673/seed_20260902
    ;;
  standard_pooled_wm)
    METHOD_NAME=standard_pooled_wm
    OUT=$RESULT_ROOT/methods/standard_pooled_wm/step_4500/seed_20260902
    ;;
  lora_tta)
    METHOD_NAME=lora_tta
    OUT=$RESULT_ROOT/methods/lora_tta/pooled_step_4500/seed_20260902
    ;;
esac
TRANSFER=$OUT/transfer
EVAL_CONFIG=$OUT/action_evaluation.yaml
if [[ "$PREDICT_SUPPORT_ACTIONS" == 1 ]]; then
  EVAL_CONFIG=$OUT/action_evaluation_predict_all_actions.yaml
fi
mkdir -p "$OUT" "$TRANSFER/raw"

.venv/bin/python - "$METHOD" "$METHOD_NAME" "$OUT" "$TRANSFER" "$EVAL_CONFIG" "$MANIFEST" "$META" "$DATASET" <<'PY'
import json
import os
import sys
from pathlib import Path
import yaml

method, method_name, output, transfer, config_path, manifest_path, metadata, dataset = sys.argv[1:]
output = Path(output)
transfer = Path(transfer)
rows = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
domain_by_source = {int(row["source_index"]): str(row["domain"]) for row in rows}
config = {
    "version": 1,
    "task": "mass_balance",
    "method_name": method_name,
    "seed": 20260902,
    "support_size": 2,
    "metadata_jsonl": metadata,
    "dataset_root": dataset,
    "output_dir": str(output / "action_evaluation"),
    "transfer_plans": [{
        "path": str(transfer / "transfer_plan.json"),
        "domain_by_source": domain_by_source,
    }],
    "action_field": "action_id",
    "action_order_field": "sampled_support_offset_m",
    "selection_strategy": "boundary_crossing",
    "environment_report_fields": ["ratio_index", "mass_ratio"],
    "action_report_fields": ["action_id", "support_bin_index", "sampled_support_offset_m"],
    "minimum_actions": 15,
    "extractor": {"main_view_width": 224, "fps": 10.0},
    "outcome": {"terminal_window": 5},
    "targets": [{"id": "balanced", "kind": "scalar_interval", "min": -3.0, "max": 3.0}],
}
if os.environ.get("PREDICT_SUPPORT_ACTIONS", "0") == "1":
    config["use_model_predictions_for_support"] = True
    config["output_dir"] = str(output / "action_evaluation_predict_all_actions")
if method in {"standard_pooled_wm", "lora_tta"}:
    config["inference"] = {
        "train_config": "configs/train/train_mass_balance_workspace_random_30ratio_train20_noleak_standard_pooled_wm_2gpu_24h.yaml",
        "checkpoint": "outputs/method_benchmarks/mass_balance_workspace_random_30ratio_train20_noleak/standard_pooled_wm/job_112174/checkpoints/step-4500.safetensors",
        "cache_key": "mass-balance-workspace-random30-standard-pooled-step4500",
        "source_transfer_plans": [manifest_path],
        "support_query_manifest": manifest_path,
        "method_output_root": str(output),
        "flat_dir_name": "flat",
        "num_inference_steps": 25,
        "cfg_scale": 1.0,
        "fps": 10,
        "quality": 6,
        "seed": 20260902,
    }
if method == "lora_tta":
    config["lora_tta"] = {
        "rank": 8,
        "alpha": 8.0,
        "target_modules": ["q", "k", "v", "o"],
        "steps": 50,
        "optimizer": "AdamW",
        "learning_rate": 1.0e-4,
        "weight_decay": 0.0,
        "gradient_clip_norm": 1.0,
        "adapter_seed": 20260708,
        "reset_per_environment": True,
        "query_updates_lora": False,
    }
path = Path(config_path)
temporary = path.with_suffix(path.suffix + ".tmp")
temporary.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
temporary.replace(path)
PY

CACHE=/tmp/$USER/bwm_shared_cache
MODEL=$CACHE/Wan2.2-TI2V-5B
mkdir -p "$MODEL" "$CACHE/trained_ckpts" "$CACHE/ckpt/BLM"
(
  flock 9
  if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then
    rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"
    touch "$MODEL/.copy_complete"
  fi
) 9>"$CACHE/Wan2.2-TI2V-5B.lock"

nvidia-smi -L
.venv/bin/python - <<'PY'
import torch
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
torch.empty(1, device="cuda")
print(f"[gpu-check] {torch.cuda.get_device_name(0)}", flush=True)
PY

if [[ "$METHOD" == ours ]]; then
  TRAIN_OUT=outputs/mass_balance_workspace_random_30ratio_train20_mainview_4env8chunk_c32_oldrandom_stage1_4300_118346
  TRAIN_CONFIG=configs/train/train_mass_balance_workspace_random_30ratio_train20_mainview_4env8chunk_stride2_curriculum_c32_old_random_stage1_4300.yaml
  TRAIN_META=data/mass_balance_workspace_random_30ratio_train20_mainview_stride2_41f_20260902/train.jsonl
  CKPT_SOURCE=$TRAIN_OUT/step-4300.safetensors
  TABLE_SOURCE=$TRAIN_OUT/step-4300.context_table.json
  LOCAL_CKPT=$CACHE/trained_ckpts/mass-balance-workspace-random30-ours-step4300.safetensors
  LOCAL_TABLE=$CACHE/trained_ckpts/mass-balance-workspace-random30-ours-step4300.context_table.json
  (
    flock 8
    [[ -s "$LOCAL_CKPT" ]] || rsync -a "$CKPT_SOURCE" "$LOCAL_CKPT"
    [[ -s "$LOCAL_TABLE" ]] || rsync -a "$TABLE_SOURCE" "$LOCAL_TABLE"
  ) 8>"$CACHE/trained_ckpts/mass-balance-workspace-random30-ours-step4300.lock"
  ACTIVE=$(.venv/bin/python - "$TRAIN_META" <<'PY'
import json, sys
values=sorted({float(json.loads(line)["friction_mu"]) for line in open(sys.argv[1]) if line.strip()})
print(",".join(map(str,values)))
PY
)
  mkdir -p "$OUT/support_stage2" "$OUT/internal_comparisons_unused"
  .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$TRAIN_CONFIG" --model_paths "$MODEL" --ckpt_path "$LOCAL_CKPT" \
    --dataset_metadata_path "$META" --dataset_base_path "$DATASET" \
    --stage2_ckpt_path "$LOCAL_CKPT" --support_metadata_path "$SUPPORT_META" \
    --support_count 2 --ttt_support_gradient_accumulation \
    --ttt_adapt_scope context --ttt_context_fp32 \
    --ttt_initial_context_table_path "$LOCAL_TABLE" --ttt_context_table_path "$LOCAL_TABLE" \
    --ttt_context_active_values "$ACTIVE" \
    --ttt_context_trajectory_path "$OUT/context_trajectory.jsonl" \
    --ttt_context_pca_output_path "$OUT/context_trajectory_pca.svg" \
    --resume_context_trajectory --skip_existing \
    --sample_indices "$SOURCES" --output_path "$OUT/support_stage2" \
    --comparison_output_path "$OUT/internal_comparisons_unused" \
    --ttt_transfer_targets_by_source "$TARGETS" \
    --ttt_transfer_output_path "$TRANSFER/raw" \
    --ttt_transfer_plan_output_path "$TRANSFER/transfer_plan.json" \
    --ttt_transfer_skip_existing \
    --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
    --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
    --num_inference_steps 25 --cfg_scale 1 --fps 10 --quality 6 --seed 20260902
  .venv/bin/python - "$TRANSFER/transfer_plan.json" "$MANIFEST" <<'PY'
import json, os, sys
from pathlib import Path
plan_path, manifest_path = map(Path, sys.argv[1:])
plan = json.loads(plan_path.read_text())
manifest = {int(row["source_index"]): row for row in json.loads(manifest_path.read_text())}
for row in plan:
    source = int(row["source_index"])
    protocol = manifest[source]
    row.update({
        "domain": protocol["domain"],
        "support_indices": protocol["support_indices"],
        "support_sample_ids": protocol["support_sample_ids"],
        "query_indices": protocol["query_indices"],
        "target_indices": protocol["query_indices"],
        "strict_bidirectional_support": protocol["strict_bidirectional_support"],
        "support_selection": protocol["support_selection"],
    })
temporary = plan_path.with_suffix(plan_path.suffix + ".tmp")
temporary.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
os.replace(temporary, plan_path)
PY
elif [[ "$METHOD" == dinov2 ]]; then
  TRAIN_CONFIG=configs/train/train_mass_balance_workspace_random_30ratio_train20_mainview_dinov2_random_k1k2_total8_4envpergpu_2gpu_4500.yaml
  CKPT_SOURCE=outputs/method_benchmarks/mass_balance_workspace_random_30ratio_train20/dinov2_concat_mlp_random_k1k2_total8_4envpergpu/seed_20260902_job_112770/checkpoints/step-4500.safetensors
  DINO=$CACHE/dinov2-base
  BLM=$CACHE/ckpt/BLM/step-12000.safetensors
  LOCAL_CKPT=$CACHE/trained_ckpts/mass-balance-random30-dino-job112770-step4500.safetensors
  EXTRACTED_WAN=$CACHE/extracted/mass-balance-random30-dino-job112770-step4500-wan.safetensors
  mkdir -p "$DINO" "$(dirname "$EXTRACTED_WAN")"
  (
    flock 8
    [[ -s "$DINO/config.json" ]] || rsync -a /afs/ir/users/c/y/cyzhou05/TTT-Physics/checkpoints/dinov2-base/ "$DINO/"
    [[ -s "$BLM" ]] || rsync -a ckpt/BLM/step-12000.safetensors "$BLM"
    [[ -s "$LOCAL_CKPT" ]] || rsync -a "$CKPT_SOURCE" "$LOCAL_CKPT"
  ) 8>"$CACHE/mass-balance-random30-dino-step4500.lock"
  mkdir -p "$OUT/flat"
  .venv/bin/python scripts/methods/infer_dinov2_event80.py \
    --config "$TRAIN_CONFIG" --dataset_metadata_path "$META" \
    --model_paths "$MODEL" --ckpt_path "$BLM" --dinov2_model_path "$DINO" \
    --dinov2_checkpoint_path "$LOCAL_CKPT" --wan_checkpoint_output "$EXTRACTED_WAN" \
    --support_indices "$SUPPORTS" --sample_indices "$QUERIES" \
    --expected_supports_per_environment 2 --output_path "$OUT/flat" \
    --num_inference_steps 25 --cfg_scale 1 --fps 10 --quality 6 --seed 20260902 --skip_existing
  .venv/bin/python scripts/evaluation/organize_grouped_transfer_outputs.py \
    --manifest "$MANIFEST" --flat-root "$OUT/flat" --output-root "$OUT" \
    --method-slug "$METHOD_NAME"
elif [[ "$METHOD" == ttt_kqv ]]; then
  TRAIN_CONFIG=configs/train/train_mass_balance_workspace_random_30ratio_train20_mainview_ttt_kqv_prequential8_4envpergpu_2gpu_24h.yaml
  CKPT_SOURCE=outputs/method_benchmarks/mass_balance_workspace_random_30ratio_train20/ttt_kqv_prequential8_4envpergpu/seed_20260902_job_111579/checkpoints/step-1673.safetensors
  BLM=$CACHE/ckpt/BLM/step-12000.safetensors
  LOCAL_CKPT=$CACHE/trained_ckpts/mass-balance-ttt-kqv-step1673.safetensors
  (
    flock 8
    [[ -s "$BLM" ]] || rsync -a ckpt/BLM/step-12000.safetensors "$BLM"
    [[ -s "$LOCAL_CKPT" ]] || rsync -a "$CKPT_SOURCE" "$LOCAL_CKPT"
  ) 8>"$CACHE/trained_ckpts/mass-balance-ttt-kqv-step1673.lock"
  mkdir -p "$OUT/flat"
  .venv/bin/python scripts/methods/infer_ttt_kqv_grouped.py \
    --config "$TRAIN_CONFIG" --dataset_metadata_path "$META" \
    --model_paths "$MODEL" --ckpt_path "$BLM" --ttt_checkpoint_path "$LOCAL_CKPT" \
    --ttt_environment_key ratio_index --support_indices "$SUPPORTS" \
    --sample_indices "$QUERIES" --expected_supports_per_environment 2 \
    --output_path "$OUT/flat" --num_inference_steps 25 --cfg_scale 1 \
    --fps 10 --quality 6 --seed 20260902 --skip_existing
  .venv/bin/python scripts/evaluation/organize_grouped_transfer_outputs.py \
    --manifest "$MANIFEST" --flat-root "$OUT/flat" --output-root "$OUT" \
    --method-slug "$METHOD_NAME"
elif [[ "$METHOD" == standard_pooled_wm ]]; then
  CKPT_SOURCE=outputs/method_benchmarks/mass_balance_workspace_random_30ratio_train20_noleak/standard_pooled_wm/job_112174/checkpoints/step-4500.safetensors
  LOCAL_CKPT=$CACHE/trained_ckpts/mass-balance-workspace-random30-standard-pooled-step4500.safetensors
  (
    flock 8
    [[ -s "$LOCAL_CKPT" ]] || rsync -a "$CKPT_SOURCE" "$LOCAL_CKPT"
  ) 8>"$CACHE/trained_ckpts/mass-balance-workspace-random30-standard-pooled-step4500.lock"
  .venv/bin/python scripts/evaluation/infer_standard_pooled_transfer.py \
    --config "$EVAL_CONFIG" --model-paths "$MODEL" --checkpoint "$LOCAL_CKPT"
elif [[ "$METHOD" == lora_tta ]]; then
  CKPT_SOURCE=outputs/method_benchmarks/mass_balance_workspace_random_30ratio_train20_noleak/standard_pooled_wm/job_112174/checkpoints/step-4500.safetensors
  LOCAL_CKPT=$CACHE/trained_ckpts/mass-balance-workspace-random30-standard-pooled-step4500.safetensors
  (
    flock 8
    [[ -s "$LOCAL_CKPT" ]] || rsync -a "$CKPT_SOURCE" "$LOCAL_CKPT"
  ) 8>"$CACHE/trained_ckpts/mass-balance-workspace-random30-standard-pooled-step4500.lock"
  .venv/bin/python scripts/methods/infer_lora_tta_transfer.py \
    --config configs/train/train_mass_balance_workspace_random_30ratio_train20_noleak_standard_pooled_wm_2gpu_24h.yaml \
    --evaluation-config "$EVAL_CONFIG" --model_paths "$MODEL" --ckpt_path "$LOCAL_CKPT"
fi

if [[ "$METHOD" == ours || "$METHOD" == dinov2 || "$METHOD" == ttt_kqv ]]; then
  .venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py --config "$EVAL_CONFIG"
  if [[ "$PREDICT_SUPPORT_ACTIONS" != 1 ]]; then
    .venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
      --metadata-path "$META" --dataset-root "$DATASET" \
      --transfer-plan "$TRANSFER/transfer_plan.json" --prediction-root "$TRANSFER/raw" \
      --output-dir "$OUT/grids_support_plus_queries" --width 224 --height 224 \
      --fps 10 --quality 6 --columns 5 --support-size 2 \
      --prediction-label "$METHOD_NAME K=2 unbalanced+balanced query"
    .venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
      --config "$EVAL_CONFIG" --lpips --lpips-net alex --lpips-device cuda --lpips-batch-size 8
  fi
fi

if [[ "$METHOD" == standard_pooled_wm ]]; then
  .venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
    --metadata-path "$META" --dataset-root "$DATASET" \
    --transfer-plan "$TRANSFER/transfer_plan.json" --prediction-root "$TRANSFER/raw" \
    --output-dir "$OUT/grids_support_plus_queries" --width 224 --height 224 \
    --fps 10 --quality 6 --columns 5 --support-size 2 --prediction-label "Pooled WM query"
fi

cp -f "$MANIFEST" "$OUT/support_query_manifest.json"
printf '%s\n' "$PROTOCOL/protocol.json" > "$OUT/support_protocol.txt"
touch "$OUT/complete"
echo "[done] method=$METHOD output=$OUT"

#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --job-name=ev80-compute
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$REPO/results/efficiency_analysis/compute_instrument:$REPO${PYTHONPATH:+:$PYTHONPATH}"

RUN_ROOT="$REPO/results/efficiency_analysis/compute_only_train/job_${SLURM_JOB_ID}"
ATTEMPT="attempt_r${SLURM_RESTART_COUNT:-0}_$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME}"
RUN="$RUN_ROOT/$ATTEMPT"
SCRATCH="/tmp/$USER/efficiency_compute_${SLURM_JOB_ID}_${ATTEMPT}"
CACHE="/tmp/$USER/bwm_shared_cache"
MODEL="$CACHE/Wan2.2-TI2V-5B"
BLM="$CACHE/BLM-step-12000.safetensors"
mkdir -p "$RUN" "$SCRATCH" "$MODEL" "$CACHE" logs/methods
printf '[benchmark_run] %s\n' "$RUN"

(
  flock 9
  if [[ ! -e "$MODEL/.copy_complete" && ! -e "$MODEL/.bwm_stage_complete" ]]; then
    rsync -aL models/Wan2.2-TI2V-5B/ "$MODEL/"
    touch "$MODEL/.copy_complete"
  fi
) 9>"$CACHE/Wan2.2-TI2V-5B.lock"
(
  flock 9
  [[ -s "$BLM" ]] || rsync -aL ckpt/BLM/step-12000.safetensors "$BLM"
) 9>"$CACHE/BLM-step-12000.lock"

.venv/bin/python - "$RUN" "$SCRATCH" "$MODEL" "$BLM" <<'PY'
import sys
from pathlib import Path
import yaml

run, scratch, model, blm = map(Path, sys.argv[1:])
sources = {
    "standard": "configs/train/train_push_box_event80_active35_standard_pooled_wm_2gpu_24h.yaml",
    "ours": "configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_random_stage1_15300.yaml",
    "dino": "configs/train/train_push_box_event80_active35_dinov2_temporal_attention_k1_3envpergpu_2gpu_24h.yaml",
    "ttt": "configs/train/train_push_box_event80_ttt_kqv_oneminute_uniform8_3envpergpu_2gpu_24h.yaml",
}
for method, source in sources.items():
    cfg = yaml.safe_load(Path(source).read_text())
    cfg["model"]["model_paths"] = str(model)
    cfg["output"]["ckpt_path"] = str(blm)
    cfg["output"]["output_path"] = str(scratch / method / "checkpoints")
    cfg["output"]["save_steps"] = 10000
    cfg["output"]["checkpoint_save_minutes"] = 10000
    cfg["output"]["checkpoint_keep_last"] = 1
    if method == "standard":
        rows = Path(cfg["dataset"]["dataset_metadata_path"]).read_text().splitlines()
        if len(rows) < 72:
            raise RuntimeError("Standard benchmark requires at least 72 clips")
        subset = run / "standard_72_clips.jsonl"
        subset.write_text("\n".join(rows[:72]) + "\n")
        cfg["dataset"]["dataset_metadata_path"] = str(subset)
        cfg["training"]["batch_size"] = 6
        cfg["training"]["num_epochs"] = 1
    elif method == "ours":
        group = cfg["grouped_context_stage1"]
        group["grouped_context_friction_groups_per_update"] = 1
        group["grouped_context_actions_per_update"] = 6
        group["grouped_context_microbatches_per_update"] = 6
        group["grouped_context_structured_updates"] = 24
        group["grouped_context_curriculum_initial_model_steps"] = 12
        group["grouped_context_curriculum_new_context_steps"] = 12
        group["grouped_context_curriculum_all_context_steps"] = 12
        group["grouped_context_curriculum_model_steps"] = 12
    elif method == "dino":
        dino = cfg["dinov2_amortized_context"]
        dino["dinov2_support_k"] = 1
        dino["dinov2_environments_per_rank"] = 1
        dino["dinov2_queries_per_environment"] = 6
        dino["dinov2_max_updates"] = 12
    else:
        cfg["ttt_kvb"]["ttt_sequence_length"] = 6
        cfg["ttt_kvb"]["ttt_environments_per_rank"] = 1
        cfg["ttt_kvb"]["ttt_max_updates"] = 12
    (run / f"{method}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

for method in standard ours dino ttt; do
  export EFF_METHOD="$method" EFF_TRACE="$RUN/$method.optimizer.jsonl"
  export EFF_DATASET_TRACE="$RUN/$method.dataset.jsonl"
  if [[ "$method" == standard ]]; then
    export EFF_DATALOADER_TRACE="$RUN/standard.dataloader.jsonl"
  else
    unset EFF_DATALOADER_TRACE
  fi
  case "$method" in
    standard) entry=scripts/train.py ;;
    ours) entry=scripts/train_stage1_grouped_context.py ;;
    dino) entry=scripts/methods/train_dinov2_event80.py ;;
    ttt) entry=scripts/methods/train_ttt_kvb_event80.py ;;
  esac
  printf '[benchmark_start] method=%s epoch=%s\n' "$method" "$(date +%s)"
  .venv/bin/python -m accelerate.commands.launch \
    --num_processes 1 --mixed_precision bf16 \
    "$entry" --config "$RUN/$method.yaml" >"$RUN/$method.log" 2>&1
  printf '[benchmark_done] method=%s epoch=%s\n' "$method" "$(date +%s)"
done

.venv/bin/python - "$RUN" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

run = Path(sys.argv[1])
phases = {
    "standard": (("model", 0, 12),),
    "ours": (("model", 0, 12), ("latent", 12, 24)),
    "dino": (("model", 0, 12),),
    "ttt": (("model", 0, 12),),
}
rows = []
for method, spans in phases.items():
    optimizer = [json.loads(line) for line in (run / f"{method}.optimizer.jsonl").read_text().splitlines()]
    dataset_path = run / f"{method}.dataset.jsonl"
    dataset = [json.loads(line) for line in dataset_path.read_text().splitlines()] if dataset_path.exists() else []
    dataloader_path = run / "standard.dataloader.jsonl"
    dataloader = (
        [json.loads(line) for line in dataloader_path.read_text().splitlines()]
        if method == "standard" and dataloader_path.exists() else []
    )
    if len(optimizer) != max(end for _, _, end in spans):
        raise RuntimeError(f"Wrong optimizer update count for {method}: {len(optimizer)}")
    if method == "standard" and len(dataloader) != len(optimizer):
        raise RuntimeError(f"Wrong Standard DataLoader count: {len(dataloader)}")
    update_rows = []
    for index, event in enumerate(optimizer):
        enclosed = [
            item for item in dataset
            if event["start_s"] <= item["start_s"]
            and item["end_s"] <= event["end_s"]
        ]
        data_s = sum(item["duration_s"] for item in enclosed)
        fetch_s = dataloader[index]["duration_s"] if dataloader else 0.0
        update_rows.append({
            "optimizer_window_s": event["duration_s"],
            "in_window_dataset_s": data_s,
            "in_window_dataset_calls": len(enclosed),
            "compute_only_s": event["duration_s"] - data_s,
            "input_inclusive_s": event["duration_s"] + fetch_s,
            "external_dataloader_s": fetch_s,
            "peak_allocated_gib": event["max_allocated_bytes"] / 2**30,
        })
    for phase, start, end in spans:
        steady = update_rows[start + 2:end]
        row = {
            "method": method,
            "phase": phase,
            "warmup_updates": 2,
            "measured_optimizer_updates": len(steady),
            "clips_per_update": 7 if method == "dino" else 6,
            "loss_bearing_clips_per_update": 6,
        }
        for key in update_rows[0]:
            row[f"median_{key}"] = round(statistics.median(item[key] for item in steady), 4)
        row["p90_compute_only_s"] = round(
            sorted(item["compute_only_s"] for item in steady)[int(0.9 * (len(steady) - 1))], 4
        )
        rows.append(row)
with (run / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows, indent=2))
PY
touch "$RUN/complete"
printf '%s\n' "$RUN" > "$RUN_ROOT/latest_complete_path.txt"

#!/usr/bin/env bash
#SBATCH --job-name=ball-l7-support
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=80G|141G|180G
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/ball-l7-support-%j.out
#SBATCH --error=logs/ball-l7-support-%j.err
set -euo pipefail

ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"
: "${SLURM_JOB_ID:?Compute allocation required}"

SOURCE_CONFIG=outputs/evaluation_real97_ball_dual6500_simlr_cluster_20260918_v1/resolved_config.json
REQUEST_DIR=outputs/evaluation_real97_ball_dual6500_simlr_cluster_supportL7_ball7_ball9_20260919_v1
REQUEST_CONFIG=$REQUEST_DIR/request_config_job${SLURM_JOB_ID}.json
PREPARED=outputs/evaluation_real97_support_overrides_20260911_v1/job${SLURM_JOB_ID}/ball_prep
OUTPUT=outputs/infer_real97_ball_dual6500_simlr_cluster_supportL7_ball7_ball9_20260919_v1

mkdir -p "$REQUEST_DIR" logs
export REQUEST_CONFIG PREPARED OUTPUT
python3 - <<'PY'
import json
import os
from pathlib import Path

source = Path("outputs/evaluation_real97_ball_dual6500_simlr_cluster_20260918_v1/resolved_config.json")
config = json.loads(source.read_text())
setting = config["tasks"]["ball"]
setting.update(
    source_prepared="outputs/evaluation_real97_ball_dual6500_simlr_cluster_20260918_v1/ball_prep",
    source_inference="outputs/infer_real97_ball_dual6500_simlr_cluster_20260918_v1",
    prepared=os.environ["PREPARED"],
    support_levels={"ball-7": [7], "ball-9": [7]},
    initial_context="explicit_training_cluster_mean",
    partial_stage2_replacement=True,
)
config.update(
    output=os.environ["OUTPUT"],
    experiment_note=(
        "Support-only rerun for ball-7 and ball-9: replace Level-2 Support with "
        "query-disjoint training Level-7 Support; retain step6500 model/table, "
        "resolved two-cluster initialization, and 3.0/1.5/0.5/0.15 x10 Stage2 schedule."
    ),
)
destination = Path(os.environ["REQUEST_CONFIG"])
temporary = destination.with_suffix(destination.suffix + ".partial")
temporary.write_text(json.dumps(config, indent=2) + "\n")
temporary.replace(destination)
PY

export PYTHONPATH="$ROOT:$ROOT/scripts:$ROOT/scripts/evaluation" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

.venv/bin/python scripts/check_real97_cuda.py --expected 1
python3 scripts/evaluation/prepare_real97_support_override.py prepare \
  --config "$REQUEST_CONFIG" --task ball --job-id "$SLURM_JOB_ID"

.venv/bin/python scripts/evaluation/infer_real97_unbounded_context.py \
  --config "$REQUEST_CONFIG" --task ball --prepared "$PREPARED" --output "$OUTPUT"

python3 scripts/evaluation/prepare_real97_support_override.py regrid \
  --config "$REQUEST_CONFIG" --task ball --job-id "$SLURM_JOB_ID"

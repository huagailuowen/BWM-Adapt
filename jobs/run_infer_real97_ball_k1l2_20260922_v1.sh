#!/usr/bin/env bash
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
#SBATCH --output=logs/real97-ball-k1l2-infer-%j.out
#SBATCH --error=logs/real97-ball-k1l2-infer-%j.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
: "${SLURM_JOB_ID:?Compute allocation required}"
VARIANT=${1:?cluster or globalmean}
case "$VARIANT" in
  cluster|globalmean) ;;
  *) echo "Unknown variant: $VARIANT" >&2; exit 2 ;;
esac
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/scripts/evaluation" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python scripts/check_real97_cuda.py --expected 1
CONFIG="configs/evaluation/real97_ball_${VARIANT}_k1l2_20260922_v1.json"
PREPARED="outputs/evaluation_real97_support_overrides_20260911_v1/job${SLURM_JOB_ID}/ball_prep"
OUTPUT="outputs/infer_real97_ball_ours_reference_job${SLURM_JOB_ID}"
STABLE="outputs/infer_real97_ball_dual6500_simlr_${VARIANT}_k1l2_20260922_v1"
if [[ -L "$STABLE" ]]; then
  [[ "$(readlink -f "$STABLE")" == "$PWD/$OUTPUT" ]] || { echo "Stable output belongs to another job" >&2; exit 1; }
elif [[ -e "$STABLE" ]]; then
  echo "Stable output path already exists" >&2
  exit 1
else
  ln -s "$PWD/$OUTPUT" "$STABLE"
fi
.venv/bin/python scripts/evaluation/prepare_real97_support_override.py prepare \
  --config "$CONFIG" --task ball --job-id "$SLURM_JOB_ID"
.venv/bin/python scripts/evaluation/infer_real97_unbounded_context.py \
  --config "$CONFIG" --task ball --prepared "$PREPARED" --output "$OUTPUT"
exec .venv/bin/python scripts/evaluation/prepare_real97_support_override.py regrid \
  --config "$CONFIG" --task ball --job-id "$SLURM_JOB_ID"

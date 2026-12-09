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
#SBATCH --output=logs/real97-globalmean-infer-%j.out
#SBATCH --error=logs/real97-globalmean-infer-%j.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
: "${SLURM_JOB_ID:?Compute allocation required}"
TASK=${1:?door, ball, or soft}
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/scripts/evaluation" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python scripts/check_real97_cuda.py --expected 1

case "$TASK" in
  door)
    CONFIG=configs/evaluation/real97_door_ours_simlr_globalmean_20260922_v1.json
    PREPARED=outputs/evaluation_real97_door_dual6500_simlr_globalmean_20260922_v1/door_prep
    OUTPUT=outputs/infer_real97_door_dual6500_simlr_globalmean_20260922_v1
    .venv/bin/python scripts/evaluation/prepare_real97_dual6500_cluster_reference.py \
      --config "$CONFIG" --task door
    exec .venv/bin/python scripts/evaluation/infer_real97_dual_latent_reference.py \
      --config outputs/evaluation_real97_door_dual6500_simlr_globalmean_20260922_v1/resolved_config.json \
      --task door --output "$OUTPUT"
    ;;
  ball)
    CONFIG=configs/evaluation/real97_ball_ours_simlr_globalmean_supportL7_20260922_v1.json
    PREPARED=outputs/evaluation_real97_support_overrides_20260911_v1/job${SLURM_JOB_ID}/ball_prep
    OUTPUT=outputs/infer_real97_ball_ours_reference_job${SLURM_JOB_ID}
    STABLE=outputs/infer_real97_ball_dual6500_simlr_globalmean_supportL7_20260922_v1
    if [[ -L "$STABLE" ]]; then
      if [[ "$(readlink -f "$STABLE")" != "$PWD/$OUTPUT" ]]; then
        PREVIOUS_TARGET=$(readlink -f "$STABLE")
        [[ ! -f "$PREVIOUS_TARGET/inference_complete.json" ]] || { echo "Stable alias targets a completed run" >&2; exit 1; }
        ln -sfnT "$PWD/$OUTPUT" "$STABLE"
      fi
    elif [[ -e "$STABLE" ]]; then
      echo "Stable output path already exists and is not this run" >&2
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
    ;;
  soft)
    CONFIG=configs/evaluation/real97_soft_ours_simlr_globalmean_20260922_v1.json
    OUTPUT=outputs/infer_real97_soft_5500_simlr_globalmean_20260922_v1
    exec .venv/bin/python scripts/evaluation/infer_real97_soft_balanced9_dual_static1.py \
      --config "$CONFIG" --output "$OUTPUT"
    ;;
  *)
    echo "Unknown task: $TASK" >&2
    exit 2
    ;;
esac

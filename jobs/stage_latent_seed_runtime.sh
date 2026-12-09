#!/usr/bin/env bash
# Source from the new latent-seed jobs to avoid importing large packages on NFS.
set -euo pipefail
latent_seed_archive_root=/hai/scratch/cyzhou05/tmp/massfric_singleview_efficiency_20261021
latent_seed_runtime_cache=/tmp/${USER}/bwm_shared_cache
latent_seed_runtime_site=${latent_seed_runtime_cache}/mf_local_runtime_20261021
mkdir -p "$latent_seed_runtime_cache" "$latent_seed_runtime_site"
printf '[runtime] staging node-local dependencies on %s\n' "$(hostname)"
(
  flock 7
  if [[ ! -f "$latent_seed_runtime_site/.full_ready" ]]; then
    if [[ ! -f "$latent_seed_runtime_site/.ready" ]]; then
      tar -xf "$latent_seed_archive_root/local_runtime.tar" -C "$latent_seed_runtime_site"
      touch "$latent_seed_runtime_site/.ready"
    fi
    tar -xf "$latent_seed_archive_root/extra_runtime.tar" -C "$latent_seed_runtime_site"
    touch "$latent_seed_runtime_site/.full_ready"
  fi
) 7>"${latent_seed_runtime_cache}/mf_local_runtime_20261021.lock"
latent_seed_code_archive=/hai/scratch/cyzhou05/tmp/latent_seed_runtime_20261110/python_sources_v1.tar
latent_seed_code_key=$(stat -c '%Y_%s' "$latent_seed_code_archive")
latent_seed_code_root=${latent_seed_runtime_cache}/latent_seed_code_${latent_seed_code_key}
mkdir -p "$latent_seed_code_root"
(
  flock 6
  if [[ ! -f "$latent_seed_code_root/.ready" ]]; then
    tar -xf "$latent_seed_code_archive" -C "$latent_seed_code_root"
    touch "$latent_seed_code_root/.ready"
  fi
) 6>"${latent_seed_code_root}.lock"
export LATENT_SEED_CODE_ROOT="$latent_seed_code_root"
export PYTHONPATH="$latent_seed_code_root:$latent_seed_code_root/scripts:$latent_seed_runtime_site${PYTHONPATH:+:$PYTHONPATH}"
export TRITON_CACHE_DIR="${latent_seed_runtime_cache}/latent_seed_triton"
export HF_HOME="${latent_seed_runtime_cache}/latent_seed_huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
printf '[runtime] ready: %s\n' "$latent_seed_runtime_site"
printf '[runtime] current source snapshot: %s\n' "$latent_seed_code_root"

#!/usr/bin/env bash
# workflow/scripts/export_vars.sh
# Usage: source workflow/scripts/export_vars.sh <threads>
# Sets common thread env vars for ANTs/ITK, FSL (OpenMP), MRtrix, and BLAS.
set -euo pipefail

T="${1:-}"
if [[ -z "${T}" || "${T}" == "0" ]]; then
  # Fallback to all cores in the container if not provided
  if command -v nproc >/dev/null 2>&1; then
    T="$(nproc --all)"
  else
    T="1"
  fi
fi

# OpenMP / math libs
export OMP_NUM_THREADS="${T}"
export OPENBLAS_NUM_THREADS="${T}"
export MKL_NUM_THREADS="${T}"
export BLIS_NUM_THREADS="${T}"
export VECLIB_MAXIMUM_THREADS="${T}"
export NUMEXPR_NUM_THREADS="${T}"

# ANTs / ITK
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${T}"

# MRtrix
export MRTRIX_NTHREADS="${T}"


echo "[threads] set to ${T}" 1>&2

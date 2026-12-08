#!/usr/bin/env bash
# Run dwifslpreproc (topup + eddy) with EddyQC for the eddy_and_topup_* rules.
#
# Usage: eddy_preproc.sh IN OUT QC_DIR NTHREADS -- <dwifslpreproc options>
#
# dwifslpreproc runs in a private scratch directory next to OUT with -nocleanup, and this
# script removes that directory afterwards. Reason: when an image axis has an odd size,
# MRtrix 3.0.8 dwifslpreproc removes the padding before EddyQC by symlinking eddy's text
# outputs and then deleting their targets. eddy_quad then fails, dwifslpreproc only warns,
# and QC_DIR gets no quad/qc.json. -nocleanup keeps the targets until the run ends.
#
# The script fails when QC_DIR/quad/qc.json is missing, so a broken EddyQC stops the run
# at this step instead of surfacing only in the subject report.
set -euo pipefail

if [[ $# -lt 4 ]]; then
    echo "usage: eddy_preproc.sh IN OUT QC_DIR NTHREADS -- <dwifslpreproc options>" >&2
    exit 2
fi
in="$1"; out="$2"; qc_dir="$3"; nthreads="$4"; shift 4
if [[ "${1:-}" == "--" ]]; then
    shift
fi

out_dir="$(dirname "$out")"
mkdir -p "$out_dir"
# A killed earlier attempt can leave its scratch (several GB on HCP data) or an old QC file.
rm -rf "$out_dir"/.dwifslpreproc.*
rm -f "$qc_dir/quad/qc.json"
scratch_root="$(mktemp -d "$out_dir/.dwifslpreproc.XXXXXX")"
cuda_prefer=""
cleanup() {
    rm -rf "$scratch_root"
    if [[ -n "$cuda_prefer" ]]; then
        rm -rf "$cuda_prefer"
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT

# Prefer a versioned eddy_cuda binary when FSL ships no plain eddy_cuda.
if ! command -v eddy_cuda >/dev/null 2>&1; then
    eddy_cuda_candidate="$(find "${FSLDIR:-/opt/fsl}/bin" -maxdepth 1 -type f -name 'eddy_cuda*' -print 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "$eddy_cuda_candidate" ]]; then
        cuda_prefer="$(mktemp -d)"
        ln -s "$eddy_cuda_candidate" "$cuda_prefer/eddy_cuda"
    fi
fi

PATH="${cuda_prefer:+$cuda_prefer:}$PATH" dwifslpreproc "$in" "$out" "$@" \
    -eddyqc_all "$qc_dir" \
    -scratch "$scratch_root" -nocleanup \
    -nthreads "$nthreads" -force

if [[ ! -s "$qc_dir/quad/qc.json" ]]; then
    echo "ERROR: EddyQC (eddy_quad) did not write $qc_dir/quad/qc.json; see the dwifslpreproc warnings above." >&2
    exit 1
fi

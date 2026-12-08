#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_NAME="${NEUROSNAKE_CONDA_ENV:-neurosnake}"
RUN_ROOT="$(mktemp -d /tmp/neurosnake-touch-checkpoint.XXXXXX)"
trap 'rm -rf "$RUN_ROOT"' EXIT

mkdir -p \
    "$RUN_ROOT/configs" \
    "$RUN_ROOT/work" \
    "$RUN_ROOT/cache" \
    "$RUN_ROOT/matplotlib"

cd "$ROOT_DIR"
PYTHONDONTWRITEBYTECODE=1 conda run -n "$ENV_NAME" python \
    Test/dryruns/prepare_dryrun_fixtures.py \
    --root "$RUN_ROOT/fixtures" >/dev/null
PYTHONDONTWRITEBYTECODE=1 conda run -n "$ENV_NAME" python \
    Test/dryruns/generate_dryrun_matrix.py \
    --output-dir "$RUN_ROOT/configs" \
    --fixtures-dir "$RUN_ROOT/fixtures" \
    --runtime local \
    --scenario thalamus_target_parcellation >/dev/null

config="$RUN_ROOT/configs/thalamus_target_parcellation.local.yaml"
PYTHONDONTWRITEBYTECODE=1 conda run -n "$ENV_NAME" python \
    Test/execution_scope_resume/prepare_touch_checkpoint_fixture.py \
    --config "$config" >/dev/null
log="$RUN_ROOT/touch.log"
if ! XDG_CACHE_HOME="$RUN_ROOT/cache" \
    MPLCONFIGDIR="$RUN_ROOT/matplotlib" \
    PYTHONDONTWRITEBYTECODE=1 \
    conda run -n "$ENV_NAME" snakemake \
        --snakefile workflow/Snakefile_sing.smk \
        --configfile "$config" \
        --directory "$RUN_ROOT/work" \
        --touch \
        --keep-going \
        --rerun-incomplete \
        --cores 2 \
        --nolock >"$log" 2>&1; then
    tail -n 100 "$log" >&2
    exit 1
fi

grep -q 'localcheckpoint run_weighted_single_target_prob_tractography_fsl_competitive' "$log"
grep -Eq 'Output files not touched because they don.t exist: .*fsl_probtrackx_receipt\.json' "$log"
if grep -q 'InputFunctionException' "$log"; then
    tail -n 100 "$log" >&2
    exit 1
fi

mapfile -t touched_receipts < <(
    find "$RUN_ROOT/fixtures/output/thalamus_target_parcellation/local" \
        -type f -name 'fsl_probtrackx_receipt.json' -print
)
if [[ ${#touched_receipts[@]} -ne 0 ]]; then
    echo "touch reconciliation unexpectedly fabricated a weighted receipt" >&2
    printf '%s\n' "${touched_receipts[@]}" >&2
    exit 1
fi

echo "touch reconciliation preserves checkpoint discovery without fabricating a valid weighted receipt"

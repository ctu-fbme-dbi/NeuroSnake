#!/usr/bin/env bash
# Touch phase of a resume whose seed omits tractography (--seed-dirs without
# fsl_tract/mrtrix_tract_st): the weighted FSL checkpoint and its target lists
# do not exist. Snakemake --touch marks the checkpoint finished without creating
# its outputs; the downstream collect/combine input functions must not read the
# absent target list or output_seeds.txt.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_NAME="${NEUROSNAKE_CONDA_ENV:-neurosnake}"
RUN_ROOT="$(mktemp -d /tmp/neurosnake-touch-unseeded.XXXXXX)"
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
# The configured_outputs boundary includes the collect/combine consumers of
# the weighted checkpoint (the cluster default).
PYTHONDONTWRITEBYTECODE=1 conda run -n "$ENV_NAME" python - "$config" <<'PY'
import sys
import yaml

path = sys.argv[1]
with open(path, encoding="utf-8") as handle:
    config = yaml.safe_load(handle)
config["execution_scope"] = {"mode": "boundary", "boundary": "configured_outputs"}
with open(path, "w", encoding="utf-8") as handle:
    yaml.safe_dump(config, handle, sort_keys=False)
PY

run_touch() {
    XDG_CACHE_HOME="$RUN_ROOT/cache" \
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
        --nolock >"$1" 2>&1
}

output_root="$RUN_ROOT/fixtures/output/thalamus_target_parcellation/local"

# Case 1: no fsl_tract seeded. The touch pass must reach the consumers.
log="$RUN_ROOT/touch.log"
if ! run_touch "$log"; then
    tail -n 100 "$log" >&2
    exit 1
fi
grep -q '^Finished jobid: [0-9]* (Rule: run_weighted_single_target_prob_tractography_fsl_competitive)$' "$log"
grep -q '^Finished jobid: [0-9]* (Rule: collect_weighted_probtrackx_st_raw_compartment)$' "$log"
grep -q '^Finished jobid: [0-9]* (Rule: combine_weighted_probtrackx_st_compartments)$' "$log"
if grep -q 'InputFunctionException' "$log"; then
    tail -n 100 "$log" >&2
    exit 1
fi
mapfile -t fabricated < <(find "$output_root" -path '*fsl_tract*' -type f -print)
if [[ ${#fabricated[@]} -ne 0 ]]; then
    echo "touch reconciliation unexpectedly created tractography files" >&2
    printf '%s\n' "${fabricated[@]}" >&2
    exit 1
fi

# Case 2: output_seeds.txt is present but its target list is not. The guard
# must not apply; strict inventory resolution still fails.
rm -rf "$output_root" "$RUN_ROOT/work/.snakemake"
mkdir -p "$output_root"
for side in left right; do
    run_dir="$output_root/merged/fsl_tract/tractography_st_${side}_ants_competitive_weight-unit"
    mkdir -p "$run_dir"
    printf 'seeds_to_mask_motor.nii.gz\n' >"$run_dir/output_seeds.txt"
done
strict_log="$RUN_ROOT/touch-strict.log"
run_touch "$strict_log" || true
if ! grep -q 'ProbtrackX target list is not a regular file' "$strict_log"; then
    echo "a present output_seeds.txt with an absent target list did not fail" >&2
    tail -n 100 "$strict_log" >&2
    exit 1
fi

echo "touch reconciliation tolerates an unseeded weighted checkpoint and stays strict otherwise"

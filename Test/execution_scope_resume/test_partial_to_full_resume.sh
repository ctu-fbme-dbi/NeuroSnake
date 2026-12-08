#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_NAME="${NEUROSNAKE_CONDA_ENV:-neurosnake}"
RUN_ROOT="$(mktemp -d /tmp/neurosnake-scope-resume.XXXXXX)"
WORK_DIR="$RUN_ROOT/workdir"
OUTPUT_DIR="$RUN_ROOT/output"
SNAKEFILE="$ROOT_DIR/Test/execution_scope_resume/Snakefile"

mkdir -p "$WORK_DIR"

run_snakemake() {
    local config_file="$1"
    XDG_CACHE_HOME="$RUN_ROOT/cache" PYTHONDONTWRITEBYTECODE=1 \
        conda run -n "$ENV_NAME" snakemake \
        --snakefile "$SNAKEFILE" \
        --configfile "$config_file" \
        --config "test_output_path=$OUTPUT_DIR" \
        --directory "$WORK_DIR" \
        --cores 1 \
        --nolock \
        --quiet
}

run_snakemake "$ROOT_DIR/Test/execution_scope_resume/partial.yaml"

upstream="$OUTPUT_DIR/upstream.txt"
registered="$OUTPUT_DIR/registered.txt"
final="$OUTPUT_DIR/final.txt"
[[ -f "$upstream" && -f "$registered" && ! -e "$final" ]]

upstream_hash_before="$(sha256sum "$upstream")"
registered_hash_before="$(sha256sum "$registered")"
upstream_mtime_before="$(stat -c '%y' "$upstream")"
registered_mtime_before="$(stat -c '%y' "$registered")"

run_snakemake "$ROOT_DIR/Test/execution_scope_resume/full.yaml"

[[ -f "$final" ]]
[[ "$(sha256sum "$upstream")" == "$upstream_hash_before" ]]
[[ "$(sha256sum "$registered")" == "$registered_hash_before" ]]
[[ "$(stat -c '%y' "$upstream")" == "$upstream_mtime_before" ]]
[[ "$(stat -c '%y' "$registered")" == "$registered_mtime_before" ]]

echo "partial-to-full execution-scope resume preserved upstream hashes and mtimes"

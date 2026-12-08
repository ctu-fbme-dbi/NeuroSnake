#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="fast"

usage() {
    cat <<'EOF'
Usage: Test/validate_repository.sh [--fast|--ci|--full|-h]

Repository validation entry point. With no option, --fast is used.

  --fast  Python tests, ruff F rules, browser-builder (Node) tests, shell syntax
          checks and the generated documentation-asset check.
  --ci    --fast, then the strict documentation build, the launcher tests in
          Test/cluster, the selective-transfer and copy-back shell tests, the
          representative local dry-run matrix and the synthetic demo plan.
  --full  --ci, then the complete dry-run matrix (local and cluster wrappers)
          and the partial-to-full execution-scope resume checks.

The commands run with the Python and Snakemake that are first on PATH, so activate
the environment first (for example `conda activate neurosnake`). Conda itself is
not required: the dry-run scripts call `conda run -n NAME ...`, and a small
stand-in that runs the command with the active interpreter is placed first on PATH.
The MRtrix traversal route refuses a detached HEAD, so run --ci and --full on a
branch. Generated state is confined to a temporary directory; set TMPDIR to move it.
EOF
}

if [[ $# -gt 1 ]]; then
    usage >&2
    exit 2
fi

case "${1:---fast}" in
    --fast) MODE="fast" ;;
    --ci) MODE="ci" ;;
    --full) MODE="full" ;;
    -h|--help)
        usage
        exit 0
        ;;
    *)
        echo "[validate] ERROR: unknown mode: $1" >&2
        usage >&2
        exit 2
        ;;
esac

for tool in python node; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "[validate] ERROR: $tool is not available on PATH." >&2
        exit 1
    fi
done
if command -v ruff >/dev/null 2>&1; then
    RUFF=(ruff)
elif python -m ruff --version >/dev/null 2>&1; then
    RUFF=(python -m ruff)
else
    echo "[validate] ERROR: ruff is not available (install it in the active environment)." >&2
    exit 1
fi
if [[ "$MODE" != fast ]]; then
    for tool in snakemake mkdocs; do
        if ! command -v "$tool" >/dev/null 2>&1; then
            echo "[validate] ERROR: $tool is not available on PATH (needed for --$MODE)." >&2
            exit 1
        fi
    done
    if ! git -C "$ROOT_DIR" symbolic-ref -q HEAD >/dev/null 2>&1; then
        echo "[validate] ERROR: HEAD is detached or this is not a git work tree; run 'git switch -c <name>' first (the traversal route needs a branch)." >&2
        exit 1
    fi
fi

RUN_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/neurosnake-validation.XXXXXX")"
cleanup() {
    rm -rf -- "$RUN_ROOT"
}
trap cleanup EXIT

mkdir -p "$RUN_ROOT/cache" "$RUN_ROOT/matplotlib" "$RUN_ROOT/tmp" "$RUN_ROOT/bin"

# `conda run -n NAME COMMAND...` becomes COMMAND... with the active interpreter.
cat > "$RUN_ROOT/bin/conda" <<'EOF'
#!/usr/bin/env bash
if [[ "${1:-}" != run ]]; then
    echo "conda stand-in: only 'conda run' is supported, got: $*" >&2
    exit 1
fi
shift
while [[ $# -gt 0 ]]; do
    case "$1" in
        -n|--name|-p|--prefix) shift 2 ;;
        --no-capture-output|--live-stream) shift ;;
        *) break ;;
    esac
done
exec "$@"
EOF
chmod +x "$RUN_ROOT/bin/conda"
export PATH="$RUN_ROOT/bin:$PATH"

export LC_ALL=C
export TZ=UTC
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT_DIR/workflow/lib${PYTHONPATH:+:$PYTHONPATH}"
export XDG_CACHE_HOME="$RUN_ROOT/cache"
export MPLCONFIGDIR="$RUN_ROOT/matplotlib"
export TMPDIR="$RUN_ROOT/tmp"

cd "$ROOT_DIR"

step() {
    local label="$1"
    shift
    echo "[validate] $label"
    "$@"
}

run_metadata() {
    step "release metadata" python -c \
        'from neurosnake.cli import VERSION; assert VERSION == open("VERSION").read().strip()'
}

run_python_tests() {
    step "Python tests" python -m pytest \
        -q -p no:cacheprovider \
        --basetemp "$RUN_ROOT/pytest" \
        workflow/scripts/tests \
        workflow/analyzes/tests \
        Test/docs \
        Test/dryruns/test_dryrun_harness.py
}

run_ruff() {
    step "ruff (F rules)" "${RUFF[@]}" check --isolated --no-cache --select F \
        workflow Test demo cluster scripts
}

run_node_tests() {
    step "browser-builder tests" node --test \
        Test/docs/command-builder.test.mjs \
        Test/docs/config-builder.test.mjs
}

run_shell_syntax() {
    echo "[validate] shell syntax"
    local script
    while IFS= read -r -d '' script; do
        bash -n "$script"
    done < <(
        find workflow Test cluster demo scripts profiles \
            -type f \( -name '*.sh' -o -name 'pre-commit' \) -print0 | sort -z
    )
}

run_docs_assets() {
    step "generated documentation assets" python workflow/scripts/generate_docs_assets.py --check
}

run_fast() {
    run_metadata
    run_python_tests
    run_ruff
    run_node_tests
    run_shell_syntax
    run_docs_assets
}

run_docs_build() {
    step "strict documentation build" mkdocs build --strict --site-dir "$RUN_ROOT/site"
}

run_cluster_tests() {
    step "launcher tests" python -m pytest \
        -q -p no:cacheprovider \
        --basetemp "$RUN_ROOT/pytest-cluster" \
        Test/cluster
    step "selective-transfer check" bash workflow/data_transfer/tests/test_pull_selected_outputs.sh
    step "copy-back check" bash workflow/scripts/tests/test_sync_copyback.sh
}

run_dryrun_preset() {
    local preset="$1"
    local runtime="$2"
    step "dry-run matrix $preset (runtime: $runtime)" \
        bash Test/dryruns/run_dryrun_matrix.sh \
        "$preset" \
        --runtime "$runtime" \
        --run-root "$RUN_ROOT/dryruns-${preset#--}-$runtime"
}

run_demo_plan() {
    step "synthetic demo plan" env \
        DEMO_DIR="$RUN_ROOT/demo-phantom" \
        RUN_DIR="$RUN_ROOT/demo-run" \
        bash demo/run_demo.sh
}

run_resume_checks() {
    local check
    for check in \
        test_partial_to_full_resume.sh \
        test_touch_partial_checkpoint_resume.sh \
        test_touch_unseeded_checkpoint_resume.sh; do
        step "execution-scope resume check: $check" bash "Test/execution_scope_resume/$check"
    done
}

echo "[validate] root=$ROOT_DIR"
echo "[validate] mode=$MODE"
echo "[validate] temporary root=$RUN_ROOT"

run_fast

case "$MODE" in
    fast) ;;
    ci)
        run_docs_build
        run_cluster_tests
        run_dryrun_preset --ci local
        run_demo_plan
        ;;
    full)
        run_docs_build
        run_cluster_tests
        run_dryrun_preset --full both
        run_demo_plan
        run_resume_checks
        ;;
esac

echo "[validate] PASS ($MODE)"

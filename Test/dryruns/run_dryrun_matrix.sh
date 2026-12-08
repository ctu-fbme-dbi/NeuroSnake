#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_NAME="${NEUROSNAKE_CONDA_ENV:-neurosnake}"
RUN_ROOT=""
RUNTIME="both"
BOOTSTRAP_BASELINE=0
MATRIX_MODE=""
SCENARIOS=()
CI_SCENARIOS=(
  preprocess_lr_rl_split
  preprocess_single_shell
  preprocess_bids_lr_rl
  quant_default_off_absent
  hcp_preprocessed_recompute
  hcp_preprocessed_reuse
  legacy_enabled_rules_compat
  auto_multishell_mrtrix
  auto_singleshell_mrtrix
  scope_configured_outputs_default
  scope_configured_outputs_explicit
  scope_preprocessed_dwi
  scope_registered_masks
  scope_tractography_inputs
  scope_tractography_outputs
  scope_parcellation_outputs
  scope_incomplete_parcellation_targets
  scope_empty_wta_blocks_legacy_fallback
  scope_configured_outputs_midline_only
  scope_midline_only_preprocessed_unavailable
  scope_legacy_fsl_inputs
  scope_legacy_mrtrix_outputs
  scope_legacy_mixed_parcellation
  scope_evaluation_outputs
  scope_unavailable_evaluation_outputs
  scope_generalized_profile_rejected
  scope_raw_until_expert
  scope_selector_conflict
  weighting_mrtrix_legacy_rejected
  weighting_mrtrix_independent_rejected
  weighting_without_wta_rejected
  weighting_sift2_namespace_rejected
  weighting_direct_fsl_reverse_weighted_allowed
  weighting_direct_mrtrix_ct_weighted_independent_rejected
  weighting_direct_mrtrix_st_weighted_independent_rejected
  weighting_direct_fsl_ct_independent_as_competitive_rejected
  weighting_direct_fsl_ct_competitive_as_independent_rejected
  weighting_direct_fsl_st_independent_as_competitive_rejected
  weighting_direct_fsl_st_competitive_as_independent_rejected
  weighting_direct_mrtrix_reverse_weighted_rejected
  weighting_direct_mrtrix_ct_wta_weighted_independent_rejected
  weighting_direct_mrtrix_ct_ratio_weighted_independent_rejected
  weighting_direct_mrtrix_st_wta_weighted_independent_rejected
  weighting_direct_mrtrix_st_ratio_weighted_independent_rejected
  weighting_direct_mrtrix_ct_prep_weighted_independent_rejected
  weighting_direct_mrtrix_st_prep_weighted_independent_rejected
  weighting_direct_mrtrix_ct_combine_weighted_independent_rejected
  weighting_direct_mrtrix_st_weighted_combine_rejected
  weighting_direct_fsl_classification_independent_rejected
  weighting_direct_mrtrix_classification_independent_rejected
  weighting_direct_fsl_equalvol_independent_rejected
  weighting_direct_mrtrix_equalvol_independent_rejected
  weighting_direct_fsl_ratio_qc_independent_rejected
  weighting_direct_mrtrix_ratio_qc_independent_rejected
  weighting_direct_fsl_microstructure_independent_rejected
  weighting_direct_mrtrix_microstructure_independent_rejected
  weighting_direct_fsl_reverse_independent_rejected
  weighting_direct_mrtrix_reverse_independent_rejected
  thalamus_target_parcellation
  striosome_p3_path_length
  striosome_matrix_waugh
  weighting_tractography_outputs
  probtrackx_cpu_backend
  weighting_st_parcellation_outputs
)

usage() {
  printf '%s\n' \
    "Usage: $0 [--ci|--full|--scenario NAME] [--runtime local|cluster|both]" \
    "          [--run-root PATH] [--bootstrap-baseline]" \
    "" \
    "Runs content-valid, isolated NeuroSnake dry-runs and asserts both route" \
    "semantics and the normalized rule/wildcard inventory." \
    "" \
    "--bootstrap-baseline allows missing frozen hashes and writes the observed" \
    "manifest to RUN_ROOT/actual_inventory.tsv; it never edits the baseline."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root)
      RUN_ROOT="$2"
      shift 2
      ;;
    --runtime)
      RUNTIME="$2"
      shift 2
      ;;
    --scenario)
      SCENARIOS+=("$2")
      shift 2
      ;;
    --ci)
      MATRIX_MODE="ci"
      shift
      ;;
    --full)
      MATRIX_MODE="full"
      shift
      ;;
    --bootstrap-baseline)
      BOOTSTRAP_BASELINE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[dryrun] ERROR: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -n "$MATRIX_MODE" && ${#SCENARIOS[@]} -gt 0 ]]; then
  echo "[dryrun] ERROR: --ci/--full cannot be combined with --scenario" >&2
  exit 2
fi
if [[ "$MATRIX_MODE" == "ci" ]]; then
  SCENARIOS=("${CI_SCENARIOS[@]}")
fi

case "$RUNTIME" in
  local|cluster|both) ;;
  *)
    echo "[dryrun] ERROR: --runtime must be local, cluster, or both" >&2
    exit 2
    ;;
esac

if [[ -z "$RUN_ROOT" ]]; then
  RUN_ROOT="$(mktemp -d /tmp/neurosnake-dryrun.XXXXXX)"
else
  mkdir -p "$RUN_ROOT"
  RUN_ROOT="$(realpath "$RUN_ROOT")"
  if [[ -n "$(find "$RUN_ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "[dryrun] ERROR: --run-root must be empty: $RUN_ROOT" >&2
    exit 2
  fi
fi

CONFIG_DIR="$RUN_ROOT/configs"
FIXTURES_DIR="$RUN_ROOT/fixtures"
LOG_DIR="$RUN_ROOT/logs"
INVENTORY_DIR="$RUN_ROOT/inventories"
COMMAND_DIR="$RUN_ROOT/commands"
RESULT_DIR="$RUN_ROOT/results"
WORK_DIR="$RUN_ROOT/workdir"
XDG_CACHE_DIR="$RUN_ROOT/cache/xdg"
MPL_CONFIG_DIR="$RUN_ROOT/cache/matplotlib"
BASELINE="$ROOT_DIR/Test/dryruns/expected_inventory.tsv"

mkdir -p \
  "$CONFIG_DIR" "$LOG_DIR" "$INVENTORY_DIR" "$COMMAND_DIR" "$RESULT_DIR" \
  "$WORK_DIR" "$XDG_CACHE_DIR" "$MPL_CONFIG_DIR"
cd "$ROOT_DIR"

echo "[dryrun] root=$ROOT_DIR"
echo "[dryrun] env=$ENV_NAME"
echo "[dryrun] run_root=$RUN_ROOT"
echo "[dryrun] runtime=$RUNTIME"

if ! command -v conda >/dev/null 2>&1; then
  echo "[dryrun] ERROR: conda is not available on PATH." >&2
  exit 1
fi

echo "[dryrun] creating content-valid synthetic fixtures"
PYTHONDONTWRITEBYTECODE=1 conda run -n "$ENV_NAME" python \
  "$ROOT_DIR/Test/dryruns/prepare_dryrun_fixtures.py" \
  --root "$FIXTURES_DIR"

GENERATOR_ARGS=(
  --output-dir "$CONFIG_DIR"
  --fixtures-dir "$FIXTURES_DIR"
  --runtime "$RUNTIME"
)
for scenario in "${SCENARIOS[@]}"; do
  GENERATOR_ARGS+=(--scenario "$scenario")
done

echo "[dryrun] generating isolated scenario configs"
PYTHONDONTWRITEBYTECODE=1 conda run -n "$ENV_NAME" python \
  "$ROOT_DIR/Test/dryruns/generate_dryrun_matrix.py" \
  "${GENERATOR_ARGS[@]}" > "$RUN_ROOT/generated_configs.txt"

mapfile -t CONFIGS < <(find "$CONFIG_DIR" -maxdepth 1 -type f -name '*.yaml' | sort)
if [[ ${#CONFIGS[@]} -eq 0 ]]; then
  echo "[dryrun] ERROR: no scenario configs generated in $CONFIG_DIR" >&2
  exit 1
fi

echo "[dryrun] scenarios=${#CONFIGS[@]}"
FAILED=()

for cfg in "${CONFIGS[@]}"; do
  stem="$(basename "$cfg" .yaml)"
  runtime="${stem##*.}"
  scenario="${stem%.*}"
  expectation="$CONFIG_DIR/$stem.expect.json"
  log="$LOG_DIR/$stem.log"
  inventory="$INVENTORY_DIR/$stem.tsv"
  commands="$COMMAND_DIR/$stem.tsv"
  result="$RESULT_DIR/$stem.json"

  case "$runtime" in
    local) snakefile="$ROOT_DIR/workflow/Snakefile_sing.smk" ;;
    cluster) snakefile="$ROOT_DIR/workflow/Snakefile_sing_cluster.smk" ;;
    *)
      echo "[dryrun] FAIL $stem (unrecognized runtime suffix)"
      FAILED+=("$stem")
      continue
      ;;
  esac

  extra_snakemake_argv=()
  mapfile -d '' -t extra_snakemake_argv < <(
    PYTHONDONTWRITEBYTECODE=1 python3 \
      "$ROOT_DIR/Test/dryruns/read_expectation_argv.py" "$expectation"
  )

  echo "[dryrun] running $scenario ($runtime)"
  set +e
  XDG_CACHE_HOME="$XDG_CACHE_DIR" MPLCONFIGDIR="$MPL_CONFIG_DIR" \
    conda run -n "$ENV_NAME" snakemake \
    --snakefile "$snakefile" \
    --configfile "$cfg" \
    --directory "$WORK_DIR" \
    --dry-run \
    --printshellcmds \
    --cores 1 \
    --nolock \
    "${extra_snakemake_argv[@]}" > "$log" 2>&1
  snakemake_exit_code=$?
  set -e

  assertion_args=(
    --log "$log"
    --expectation "$expectation"
    --inventory "$inventory"
    --commands "$commands"
    --baseline "$BASELINE"
    --fixture-root "$FIXTURES_DIR"
    --result "$result"
    --snakemake-exit-code "$snakemake_exit_code"
  )
  if [[ "$BOOTSTRAP_BASELINE" -eq 1 ]]; then
    assertion_args+=(--allow-missing-baseline)
  fi
  if PYTHONDONTWRITEBYTECODE=1 conda run -n "$ENV_NAME" python \
      "$ROOT_DIR/Test/dryruns/assert_dryrun_inventory.py" \
      "${assertion_args[@]}"; then
    :
  else
    echo "[dryrun] FAIL $stem (dry-run assertion; Snakemake exit=$snakemake_exit_code)"
    FAILED+=("$stem")
  fi
done

if ! PYTHONDONTWRITEBYTECODE=1 conda run -n "$ENV_NAME" python \
    "$ROOT_DIR/Test/dryruns/assert_inventory_parity.py" \
    --expectations-dir "$CONFIG_DIR" \
    --inventories-dir "$INVENTORY_DIR" \
    --commands-dir "$COMMAND_DIR"; then
  FAILED+=("inventory_parity")
fi

if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "[dryrun] FAILED scenarios:"
  printf '  - %s\n' "${FAILED[@]}"
  echo "[dryrun] no baseline-candidate manifest was written"
  echo "[dryrun] artifacts retained at $RUN_ROOT"
  exit 1
fi

PYTHONDONTWRITEBYTECODE=1 conda run -n "$ENV_NAME" python \
  "$ROOT_DIR/Test/dryruns/write_inventory_manifest.py" \
  --results-dir "$RESULT_DIR" \
  --output "$RUN_ROOT/actual_inventory.tsv"

echo "[dryrun] all scenario assertions passed (known defects may be XFAIL)"
echo "[dryrun] actual inventory manifest: $RUN_ROOT/actual_inventory.tsv"
echo "[dryrun] artifacts retained at $RUN_ROOT"

# Helpers for the HCP hooks. Sourced, never executed. Needs the contract variables from README.md.

_HOOKS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib.sh
source "$_HOOKS_DIR/../lib.sh"

hcp_require_contract() {
    local name
    for name in SRC DST SUBJECT NEUROSNAKE_CONFIG NEUROSNAKE_CHECKOUT NEUROSNAKE_SCRATCH NEUROSNAKE_CONTAINER_RUNTIME; do
        [[ -n "${!name:-}" ]] || die "hook needs $name in its environment"
    done
    [[ -d "$SRC" ]] || die "subject folder not found: $SRC"
    [[ -d "$DST" ]] || die "staging folder not found: $DST"
}

# hook_config_get KEY: prints a dotted key from NEUROSNAKE_CONFIG. Lists are comma-joined, booleans print 1 or 0,
# a missing or null key prints nothing.
hook_config_get() {
    python - "$NEUROSNAKE_CONFIG" "$1" <<'PY'
import sys

import yaml

with open(sys.argv[1], encoding="utf-8") as handle:
    node = yaml.safe_load(handle) or {}
for part in sys.argv[2].split("."):
    if not isinstance(node, dict) or part not in node:
        sys.exit(0)
    node = node[part]
if node is None:
    sys.exit(0)
if isinstance(node, bool):
    print(int(node))
elif isinstance(node, list):
    print(",".join(str(item) for item in node))
else:
    print(node)
PY
}

# Phase pair from the study config; LR,RL when no config is set (readiness checks run without one).
hcp_phase_pair() {
    local value=""
    if [[ -n "${NEUROSNAKE_CONFIG:-}" ]]; then
        value="$(hook_config_get dwi_preprocessing.phase_pair)"
    fi
    printf '%s\n' "${value:-LR,RL}"
}

hcp_reuse_bedpostx() {
    if [[ -n "${HCP_REUSE_BEDPOSTX:-}" ]]; then
        printf '%s\n' "$HCP_REUSE_BEDPOSTX"
    elif [[ -n "${NEUROSNAKE_CONFIG:-}" ]]; then
        hook_config_get input_data.hcp_preprocessed.reuse_bedpostx
    fi
}

hcp_split_list() {
    local -a items=()
    IFS=', ' read -r -a items <<< "$1"
    if (( ${#items[@]} )); then
        printf '%s\n' "${items[@]}"
    fi
    return 0
}

# Copies selected prior output folders of the subject into the job scratch output. Never touches SRC.
hook_seed_outputs() {
    local directory
    [[ -n "${HCP_SEED_OUTPUT_DIRS:-}" ]] || return 0
    while IFS= read -r directory; do
        [[ "$directory" =~ ^[A-Za-z0-9_.-]+$ ]] || die "unsafe HCP_SEED_OUTPUT_DIRS entry: $directory"
        [[ "$directory" != "base" ]] || die "base belongs in HCP_STAGE_DIRS, not HCP_SEED_OUTPUT_DIRS"
        [[ -d "$SRC/$directory" ]] || die "selected prior output directory not found: $SRC/$directory"
        mkdir -p "$NEUROSNAKE_SCRATCH/Data/output/$SUBJECT/$directory"
        cp -a "$SRC/$directory"/. "$NEUROSNAKE_SCRATCH/Data/output/$SUBJECT/$directory"/
    done < <(hcp_split_list "$HCP_SEED_OUTPUT_DIRS")
    log "Seeded selected prior outputs for $SUBJECT: $HCP_SEED_OUTPUT_DIRS"
}

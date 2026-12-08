#!/usr/bin/env bash
# Selectively download publication-relevant NeuroSnake outputs over SSH.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

REMOTE=""
REMOTE_RUN=""
LOCAL_ROOT=""
MANIFEST="$SCRIPT_DIR/manifests/scientific_core.patterns"
BACKEND="auto"
SSH_PORT=""
IDENTITY_FILE=""
SUBJECTS="all"
DRY_RUN=0
LIST_ONLY=0
WRITE_INVENTORY=1
NORMALIZE_COPY_OF_TARGET_ENGINES=0

usage() {
    cat <<'EOF'
Usage:
  pull_selected_outputs.sh --config FILE [OPTIONS]
  pull_selected_outputs.sh --remote USER@HOST --remote-run PATH --local-root PATH [OPTIONS]

Required (in a config or on the command line):
  --remote USER@HOST       SSH host, for example user@host
  --remote-run PATH        Remote NeuroSnake run root containing output/
  --local-root PATH        Local parent directory for downloaded runs

Options:
  --manifest FILE          Allow-list pattern file (default: scientific_core.patterns)
  --subjects LIST          Comma-separated subject IDs, or all (default: all)
  --backend MODE           auto, rsync, or scp (default: auto)
  --port NUMBER            SSH port
  --identity FILE          SSH private-key path
  --dry-run                Show selected paths and transfer command without copying
  --list-only              Show selected paths, then stop
  --no-inventory           Do not write selected_files.sha256.tsv after transfer
  --normalize-copy-of-target-engines
                           One-run recovery override: accept directories named
                           "Copy of fsl"/"Copy of mrtrix" remotely and store
                           them locally as canonical fsl/mrtrix directories.
  -h, --help               Show this help

The local destination is always:
  LOCAL_ROOT/<basename-of-REMOTE_RUN>/

Config files use literal KEY=VALUE lines. Supported keys are REMOTE,
REMOTE_RUN, LOCAL_ROOT, MANIFEST, BACKEND, SSH_PORT, IDENTITY_FILE, SUBJECTS,
WRITE_INVENTORY. Values are not executed as shell code.
EOF
}

die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

trim() {
    local value="$1"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    printf '%s' "$value"
}

read_config() {
    local file="$1" line key value
    [[ -f "$file" ]] || die "Config not found: $file"
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="$(trim "$line")"
        [[ -z "$line" || "${line:0:1}" == "#" ]] && continue
        [[ "$line" == *=* ]] || die "Invalid config line (expected KEY=VALUE): $line"
        key="$(trim "${line%%=*}")"
        value="$(trim "${line#*=}")"
        if [[ "$value" == \"*\" && "$value" == *\" ]]; then
            value="${value:1:${#value}-2}"
        elif [[ "$value" == \'*\' && "$value" == *\' ]]; then
            value="${value:1:${#value}-2}"
        fi
        case "$key" in
            REMOTE) REMOTE="$value" ;;
            REMOTE_RUN) REMOTE_RUN="$value" ;;
            LOCAL_ROOT) LOCAL_ROOT="$value" ;;
            MANIFEST) MANIFEST="$value" ;;
            BACKEND) BACKEND="$value" ;;
            SSH_PORT) SSH_PORT="$value" ;;
            IDENTITY_FILE) IDENTITY_FILE="$value" ;;
            SUBJECTS) SUBJECTS="$value" ;;
            WRITE_INVENTORY) WRITE_INVENTORY="$value" ;;
            *) die "Unsupported config key: $key" ;;
        esac
    done < "$file"
}

# Read --config first so explicit command-line values can override it.
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    if [[ "${args[i]}" == "--config" ]]; then
        ((i + 1 < ${#args[@]})) || die "--config requires a file"
        read_config "${args[i + 1]}"
        ((i++))
    elif [[ "${args[i]}" == --config=* ]]; then
        read_config "${args[i]#*=}"
    fi
done

while (($#)); do
    case "$1" in
        --config) shift 2 ;;
        --config=*) shift ;;
        --remote) REMOTE="${2:-}"; shift 2 ;;
        --remote-run) REMOTE_RUN="${2:-}"; shift 2 ;;
        --local-root) LOCAL_ROOT="${2:-}"; shift 2 ;;
        --manifest) MANIFEST="${2:-}"; shift 2 ;;
        --subjects) SUBJECTS="${2:-}"; shift 2 ;;
        --backend) BACKEND="${2:-}"; shift 2 ;;
        --port) SSH_PORT="${2:-}"; shift 2 ;;
        --identity) IDENTITY_FILE="${2:-}"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --list-only) LIST_ONLY=1; shift ;;
        --no-inventory) WRITE_INVENTORY=0; shift ;;
        --normalize-copy-of-target-engines)
            NORMALIZE_COPY_OF_TARGET_ENGINES=1
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1" ;;
    esac
done

[[ -n "$REMOTE" ]] || die "--remote is required"
[[ -n "$REMOTE_RUN" ]] || die "--remote-run is required"
[[ -n "$LOCAL_ROOT" ]] || die "--local-root is required"
[[ "$REMOTE_RUN" == /* ]] || die "--remote-run must be an absolute path"
[[ -f "$MANIFEST" ]] || die "Manifest not found: $MANIFEST"
[[ "$BACKEND" =~ ^(auto|rsync|scp)$ ]] || die "--backend must be auto, rsync, or scp"
[[ "$WRITE_INVENTORY" =~ ^(0|1)$ ]] || die "WRITE_INVENTORY must be 0 or 1"
if [[ -n "$SSH_PORT" ]]; then
    [[ "$SSH_PORT" =~ ^[0-9]+$ ]] || die "SSH_PORT must be numeric"
fi
[[ "$REMOTE_RUN" != "/" ]] || die "Refusing to use / as the remote run root"

REMOTE_RUN="${REMOTE_RUN%/}"
run_name="${REMOTE_RUN##*/}"
[[ -n "$run_name" && "$run_name" != "." && "$run_name" != ".." ]] || \
    die "Could not determine a safe run name from: $REMOTE_RUN"
LOCAL_ROOT="${LOCAL_ROOT%/}"
local_run="$LOCAL_ROOT/$run_name"

ssh_args=()
scp_args=(-p)
if [[ -n "$SSH_PORT" ]]; then
    ssh_args+=(-p "$SSH_PORT")
    scp_args+=(-P "$SSH_PORT")
fi
if [[ -n "$IDENTITY_FILE" ]]; then
    ssh_args+=(-i "$IDENTITY_FILE")
    scp_args+=(-i "$IDENTITY_FILE")
fi

includes=()
excludes=()
while IFS= read -r line || [[ -n "$line" ]]; do
    line="$(trim "$line")"
    [[ -z "$line" || "${line:0:1}" == "#" ]] && continue
    [[ "$line" != /* ]] || die "Manifest patterns must be relative: $line"
    if [[ "${line:0:1}" == "!" ]]; then
        excludes+=("${line:1}")
    else
        includes+=("$line")
    fi
done < "$MANIFEST"
((${#includes[@]} > 0)) || die "Manifest contains no include patterns: $MANIFEST"

declare -A wanted_subjects=()
if [[ "$SUBJECTS" != "all" ]]; then
    IFS=',' read -r -a subject_values <<< "$SUBJECTS"
    for subject in "${subject_values[@]}"; do
        subject="$(trim "$subject")"
        [[ -n "$subject" && "$subject" != */* ]] || die "Invalid subject ID: $subject"
        wanted_subjects["$subject"]=1
    done
    ((${#wanted_subjects[@]} > 0)) || die "--subjects did not contain any subject IDs"
fi

matches_pattern() {
    local path="$1" pattern
    for pattern in "${includes[@]}"; do
        [[ "$path" == $pattern ]] && return 0
    done
    return 1
}

is_excluded() {
    local path="$1" pattern
    for pattern in "${excludes[@]}"; do
        [[ "$path" == $pattern ]] && return 0
    done
    return 1
}

subject_is_selected() {
    local path="$1" rest subject
    [[ "$SUBJECTS" == "all" ]] && return 0
    # Run-level provenance and logs do not belong to one subject and are retained.
    [[ "$path" == output/* ]] || return 0
    rest="${path#output/}"
    subject="${rest%%/*}"
    [[ -n "${wanted_subjects[$subject]+yes}" ]]
}

printf -v quoted_remote_run '%q' "$REMOTE_RUN"
if ((NORMALIZE_COPY_OF_TARGET_ENGINES)); then
    # Canonical engine trees can be unreadable beside readable "Copy of ..."
    # replacements. Prune the canonical roots so remote find never descends into them.
    remote_find="LC_ALL=C find $quoted_remote_run "
    remote_find+="\\( -type d \\( "
    remote_find+="-path '*/target_parcellation/fsl' -o "
    remote_find+="-path '*/target_parcellation/mrtrix' "
    remote_find+="\\) -prune \\) -o -type f -printf '%P\\n'"
else
    remote_find="LC_ALL=C find $quoted_remote_run -type f -printf '%P\\n'"
fi
printf 'Inspecting %s:%s ...\n' "$REMOTE" "$REMOTE_RUN" >&2
remote_index="$(mktemp)"
files_from=""
alias_stage=""
inventory_previous=""
inventory_new=""
inventory_sorted=""
cleanup() {
    rm -f -- "$remote_index"
    [[ -z "$files_from" ]] || rm -f -- "$files_from"
    [[ -z "$inventory_previous" ]] || rm -f -- "$inventory_previous"
    [[ -z "$inventory_new" ]] || rm -f -- "$inventory_new"
    [[ -z "$inventory_sorted" ]] || rm -f -- "$inventory_sorted"
    if [[ -n "$alias_stage" && "$alias_stage" == "$LOCAL_ROOT"/.neurosnake-copy-alias.* ]]; then
        rm -rf -- "$alias_stage"
    fi
}
trap cleanup EXIT
ssh "${ssh_args[@]}" "$REMOTE" "$remote_find" > "$remote_index"
mapfile -t remote_files < "$remote_index"

selected=()
selected_local=()
declare -A seen_local_paths=()
alias_fsl_files=0
alias_mrtrix_files=0
for rel in "${remote_files[@]}"; do
    [[ -n "$rel" ]] || continue
    if matches_pattern "$rel" && ! is_excluded "$rel" && subject_is_selected "$rel"; then
        local_rel="$rel"
        if ((NORMALIZE_COPY_OF_TARGET_ENGINES)); then
            case "$rel" in
                output/*/target_parcellation/Copy\ of\ fsl/*)
                    local_rel="${rel/\/target_parcellation\/Copy of fsl\//\/target_parcellation\/fsl\/}"
                    alias_fsl_files=$((alias_fsl_files + 1))
                    ;;
                output/*/target_parcellation/Copy\ of\ mrtrix/*)
                    local_rel="${rel/\/target_parcellation\/Copy of mrtrix\//\/target_parcellation\/mrtrix\/}"
                    alias_mrtrix_files=$((alias_mrtrix_files + 1))
                    ;;
            esac
        fi
        [[ -z "${seen_local_paths[$local_rel]+present}" ]] \
            || die "multiple remote files map to the same local path: $local_rel"
        seen_local_paths["$local_rel"]=1
        selected+=("$rel")
        selected_local+=("$local_rel")
    fi
done

((${#selected[@]} > 0)) || die "No remote files matched $MANIFEST"
if ((NORMALIZE_COPY_OF_TARGET_ENGINES)); then
    ((alias_fsl_files > 0)) \
        || die "override requested but no 'Copy of fsl' artifact files were selected"
    ((alias_mrtrix_files > 0)) \
        || die "override requested but no 'Copy of mrtrix' artifact files were selected"
    printf 'One-run alias override: Copy of fsl -> fsl (%d files); Copy of mrtrix -> mrtrix (%d files).\n' \
        "$alias_fsl_files" "$alias_mrtrix_files" >&2
fi
printf 'Selected %d of %d remote files.\n' "${#selected[@]}" "${#remote_files[@]}" >&2
printf 'Destination: %s\n' "$local_run" >&2
printf '%s\n' "${selected[@]}"

((LIST_ONLY)) && exit 0

if [[ "$BACKEND" == "auto" ]]; then
    if command -v rsync >/dev/null 2>&1 && \
       ssh "${ssh_args[@]}" "$REMOTE" "command -v rsync >/dev/null 2>&1"; then
        BACKEND="rsync"
    else
        BACKEND="scp"
    fi
fi
printf 'Transfer backend: %s\n' "$BACKEND" >&2

if ((DRY_RUN)); then
    printf 'Dry run: no files copied.\n' >&2
    exit 0
fi

transfer_run="$local_run"
if ((NORMALIZE_COPY_OF_TARGET_ENGINES)); then
    mkdir -p "$LOCAL_ROOT"
    alias_stage="$(mktemp -d "$LOCAL_ROOT/.neurosnake-copy-alias.XXXXXX")"
    transfer_run="$alias_stage/$run_name"
fi
mkdir -p "$transfer_run"
if [[ "$BACKEND" == "rsync" ]]; then
    files_from="$(mktemp)"
    printf '%s\n' "${selected[@]}" > "$files_from"
    rsync_ssh=(ssh "${ssh_args[@]}")
    printf -v rsync_shell '%q ' "${rsync_ssh[@]}"
    rsync -a --partial --protect-args --files-from="$files_from" \
        -e "${rsync_shell% }" "$REMOTE:$REMOTE_RUN/" "$transfer_run/"
else
    for rel in "${selected[@]}"; do
        mkdir -p "$transfer_run/$(dirname -- "$rel")"
        scp "${scp_args[@]}" "$REMOTE:$REMOTE_RUN/$rel" "$transfer_run/$rel"
    done
fi

if ((NORMALIZE_COPY_OF_TARGET_ENGINES)); then
    for engine in fsl mrtrix; do
        while IFS= read -r -d '' alias_dir; do
            canonical_dir="${alias_dir%/*}/$engine"
            [[ ! -e "$canonical_dir" ]] \
                || die "staged canonical engine directory already exists: $canonical_dir"
            mv -- "$alias_dir" "$canonical_dir"
            relative_dir="${canonical_dir#"$transfer_run"/}"
            [[ ! -e "$local_run/$relative_dir" ]] \
                || die "refusing to overwrite existing local engine directory: $local_run/$relative_dir"
        done < <(
            find "$transfer_run/output" -type d \
                -path "*/target_parcellation/Copy of $engine" -print0
        )
    done
    mkdir -p "$local_run"
    cp -a "$transfer_run"/. "$local_run"/
fi

if ((WRITE_INVENTORY)); then
    inventory="$local_run/selected_files.sha256.tsv"
    inventory_previous="$(mktemp)"
    if [[ -f "$inventory" ]]; then
        IFS=$'\t' read -r previous_path previous_size previous_sha previous_source < "$inventory"
        [[ "$previous_path" == "relative_path" && "$previous_size" == "size_bytes" \
            && "$previous_sha" == "sha256" && "$previous_source" == "remote_source" ]] \
            || die "Existing inventory has an unsupported header: $inventory"
        cp -- "$inventory" "$inventory_previous"
    fi
    inventory_new="$(mktemp "$local_run/.selected_files.sha256.tsv.XXXXXX")"
    {
        printf 'relative_path\tsize_bytes\tsha256\tremote_source\n'
        if [[ -s "$inventory_previous" ]]; then
            while IFS=$'\t' read -r old_rel old_size old_sha old_source; do
                [[ "$old_rel" != "relative_path" ]] || continue
                [[ -n "$old_rel" && -f "$local_run/$old_rel" ]] || continue
                [[ -z "${seen_local_paths[$old_rel]+selected_now}" ]] || continue
                printf '%s\t%s\t%s\t%s\n' \
                    "$old_rel" "$old_size" "$old_sha" "$old_source"
            done < "$inventory_previous"
        fi
        for ((index = 0; index < ${#selected[@]}; index++)); do
            rel="${selected[index]}"
            local_rel="${selected_local[index]}"
            local_file="$local_run/$local_rel"
            [[ -f "$local_file" ]] || die "Transferred file is missing: $local_file"
            size="$(stat -c '%s' "$local_file")"
            checksum="$(sha256sum "$local_file")"
            checksum="${checksum%% *}"
            printf '%s\t%s\t%s\t%s:%s/%s\n' \
                "$local_rel" "$size" "$checksum" "$REMOTE" "$REMOTE_RUN" "$rel"
        done
    } > "$inventory_new"
    inventory_sorted="$(mktemp "$local_run/.selected_files.sha256.sorted.XXXXXX")"
    {
        head -n 1 "$inventory_new"
        tail -n +2 "$inventory_new" | LC_ALL=C sort -t $'\t' -k1,1
    } > "$inventory_sorted"
    mv -- "$inventory_sorted" "$inventory"
    inventory_sorted=""
    rm -f -- "$inventory_new"
    inventory_new=""
    printf 'Wrote inventory: %s\n' "$inventory" >&2
fi

printf 'Transfer complete: %s\n' "$local_run" >&2

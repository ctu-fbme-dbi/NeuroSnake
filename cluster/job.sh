#!/usr/bin/env bash
# Compute-node job: stage a study into job scratch, run NeuroSnake, copy results back.
# Run as: NEUROSNAKE_JOB_FILE=/abs/batch_01.job bash cluster/job.sh
# The scheduler may run a spooled copy of this script, so every path is derived from NEUROSNAKE_SRC.
set -euo pipefail

if [[ -z "${NEUROSNAKE_JOB_FILE:-}" ]]; then
    printf 'ERROR: NEUROSNAKE_JOB_FILE is not set\n' >&2
    exit 1
fi
# shellcheck source=/dev/null
source "$NEUROSNAKE_JOB_FILE"
if [[ -z "${NEUROSNAKE_SRC:-}" ]]; then
    printf 'ERROR: NEUROSNAKE_SRC is not set in %s\n' "$NEUROSNAKE_JOB_FILE" >&2
    exit 1
fi
# shellcheck source=/dev/null
source "$NEUROSNAKE_SRC/cluster/lib.sh"

: "${NEUROSNAKE_SITE:=}"
: "${NEUROSNAKE_CONFIG:=}"
: "${SUBJECTS:=}"
: "${OUTPUT_DIR:=}"
: "${MODE:=run}"
: "${HOOK:=}"
declare -p HOOK_ENV >/dev/null 2>&1 || HOOK_ENV=()
: "${SEED_OUTPUT_DIR:=}"
: "${SEED_OUTPUT_DIRS:=}"
: "${RERUN_MRTRIX_TRACTOGRAPHY:=0}"
: "${COPY_BACK:=1}"
: "${COPY_BACK_BACKEND:=rsync}"
: "${COPY_BACK_OUTPUT_DIRS:=}"
: "${COPY_INPUT_BACK:=0}"
: "${CAPTURE_PROVENANCE:=1}"
: "${REQUIRE_PROVENANCE:=0}"
: "${REQUIRE_CLEAN_SOURCE:=0}"
: "${EXPECTED_SOURCE_COMMIT:=}"
: "${PROVENANCE_CONTAINERS:=}"
: "${REQUIRED_FSL_VERSION:=}"
: "${MINIMUM_PTX2_VERSION:=2111.8}"
: "${REQUIRED_MRTRIX_COMMIT:=}"
: "${VALIDATE_TARGET_PARCELLATIONS:=0}"
: "${EXTRA_SNAKEMAKE_ARGS:=}"
: "${EXTRA_SNAKEMAKE_ARGS_JSON:=}"
: "${SNAKEMAKE_MEM_MB:=}"
: "${GPU_COUNT:=0}"
: "${GPU_SLOTS:=$GPU_COUNT}"
: "${EDDY_MEM_MB:=}"
: "${SNAKE_PROFILE:=}"
: "${NEUROSNAKE_STRICT_CONFIRMATORY:=0}"
: "${WALLTIME:=}"
: "${RUN_DEADLINE_RESERVE:=02:00:00}"
: "${STUDY_SHA256:=}"
: "${INPUT_AUDIT:=1}"
: "${INCREMENTAL_COPYBACK_MINUTES:=30}"
: "${SEED_OUTPUT_SCOPE:=all}"
: "${ENVIRONMENT_CHECK_ATTEMPTS:=4}"
: "${ENVIRONMENT_CHECK_WAIT:=5}"
: "${ENVIRONMENT_CHECK_TIMEOUT:=20}"
: "${FAIL_ON_SKIP:=0}"

case "$MODE" in
    run|plan|prepare|touch|touch_then_run) ;;
    *) die "MODE must be run, plan, prepare, touch or touch_then_run (got: $MODE)" ;;
esac
[[ -n "$NEUROSNAKE_CONFIG" && -f "$NEUROSNAKE_CONFIG" ]] \
    || die "NEUROSNAKE_CONFIG is not a file: ${NEUROSNAKE_CONFIG:-<unset>}"
[[ -n "$SUBJECTS" ]] || die "SUBJECTS is empty"
[[ -z "$HOOK" || -x "$HOOK" ]] || die "hook is not an executable file: $HOOK"
[[ "$OUTPUT_DIR" == /* && "$OUTPUT_DIR" != / ]] \
    || die "OUTPUT_DIR must be an absolute path other than /"
if [[ -n "$SEED_OUTPUT_DIRS" && -z "$SEED_OUTPUT_DIR" ]]; then
    die "SEED_OUTPUT_DIRS requires SEED_OUTPUT_DIR"
fi
if to_bool "$RERUN_MRTRIX_TRACTOGRAPHY" && [[ -z "$SEED_OUTPUT_DIR" ]]; then
    die "RERUN_MRTRIX_TRACTOGRAPHY=1 requires SEED_OUTPUT_DIR"
fi
case "$SEED_OUTPUT_SCOPE" in
    all|pre_tractography) ;;
    *) die "SEED_OUTPUT_SCOPE must be all or pre_tractography (got: $SEED_OUTPUT_SCOPE)" ;;
esac
if [[ "$SEED_OUTPUT_SCOPE" != all && -z "$SEED_OUTPUT_DIR" ]]; then
    die "SEED_OUTPUT_SCOPE=$SEED_OUTPUT_SCOPE requires SEED_OUTPUT_DIR"
fi
if [[ "$SEED_OUTPUT_SCOPE" != all && -n "$SEED_OUTPUT_DIRS" ]]; then
    die "SEED_OUTPUT_SCOPE and SEED_OUTPUT_DIRS are mutually exclusive"
fi
[[ "$INCREMENTAL_COPYBACK_MINUTES" =~ ^[0-9]+$ ]] \
    || die "INCREMENTAL_COPYBACK_MINUTES must be a non-negative integer (got: $INCREMENTAL_COPYBACK_MINUTES)"
# A leading zero would be read as octal.
INCREMENTAL_COPYBACK_MINUTES=$((10#$INCREMENTAL_COPYBACK_MINUTES))
case "$COPY_BACK_BACKEND" in
    rsync|cp) ;;
    *) die "COPY_BACK_BACKEND must be rsync or cp" ;;
esac
if to_bool "$COPY_BACK" && [[ "$COPY_BACK_BACKEND" == rsync ]]; then
    command -v rsync >/dev/null 2>&1 || die "COPY_BACK_BACKEND=rsync requires rsync on the compute node"
fi
if to_bool "$REQUIRE_PROVENANCE" && ! to_bool "$CAPTURE_PROVENANCE"; then
    die "REQUIRE_PROVENANCE=1 requires CAPTURE_PROVENANCE=1"
fi
reserve_seconds="$(duration_seconds "$RUN_DEADLINE_RESERVE")" \
    || die "RUN_DEADLINE_RESERVE must be [D-]HH:MM:SS or 0 (got: $RUN_DEADLINE_RESERVE)"
[[ "$ENVIRONMENT_CHECK_ATTEMPTS" =~ ^[1-9][0-9]*$ ]] \
    || die "ENVIRONMENT_CHECK_ATTEMPTS must be a positive integer (got: $ENVIRONMENT_CHECK_ATTEMPTS)"
[[ "$ENVIRONMENT_CHECK_WAIT" =~ ^[0-9]+$ ]] \
    || die "ENVIRONMENT_CHECK_WAIT must be a non-negative integer of seconds (got: $ENVIRONMENT_CHECK_WAIT)"
[[ "$ENVIRONMENT_CHECK_TIMEOUT" =~ ^[1-9][0-9]*$ ]] \
    || die "ENVIRONMENT_CHECK_TIMEOUT must be a positive integer of seconds (got: $ENVIRONMENT_CHECK_TIMEOUT)"
case "$FAIL_ON_SKIP" in
    0|1|true|false|TRUE|FALSE|yes|no|YES|NO) ;;
    *) die "FAIL_ON_SKIP must be 0 or 1 (got: $FAIL_ON_SKIP)" ;;
esac

cluster_load_site "$NEUROSNAKE_SITE"
umask 0007
scratch="$(cluster_resolve_scratch)"
if ! declare -F site_activate >/dev/null; then
    site_activate() { :; }
fi
sched_id="$(sched_job_id)"

# Environment readable: the interpreter, then everything the study reads from the host. The
# environment lives on network storage; a stale file handle there once ended a job after 40 s with
# nothing that named the cause. Each step is tried a bounded number of times, a fault that stays ends
# the job in seconds with exit 75, and nothing is staged before this passes.
py=""
start_interpreter() {
    site_activate || return 1
    if [[ -n "${NEUROSNAKE_PYTHON:-}" ]]; then
        py="$NEUROSNAKE_PYTHON"
    else
        py="$(command -v python)" || return 1
    fi
    "$py" -c pass
}
if ! cluster_retry_environment start_interpreter; then
    cluster_environment_unavailable ENV_INTERPRETER_UNAVAILABLE \
        "the NeuroSnake interpreter did not start in $ENVIRONMENT_ATTEMPTS_USED attempt(s) (site_activate, then '${py:-python} -c pass'); see the messages above" \
        "${sched_id:-direct}"
fi
if (( ENVIRONMENT_ATTEMPTS_USED > 1 )); then
    log "Environment recovered: the interpreter started on attempt $ENVIRONMENT_ATTEMPTS_USED"
fi
"$py" -c 'import yaml' >/dev/null 2>&1 \
    || die "$py cannot import yaml; set NEUROSNAKE_PYTHON to the NeuroSnake environment interpreter"
export NEUROSNAKE_PYTHON="$py"

if [[ -n "$sched_id" ]]; then
    job_id="$sched_id"
else
    job_id="direct-$(date -u '+%Y%m%dT%H%M%SZ')-$$"
fi
job_key="$(printf '%s' "$job_id" | tr -c 'A-Za-z0-9._-' '_')"
record_dir="$OUTPUT_DIR/.neurosnake/cluster/jobs/$job_key"
read -r -a subjects <<< "${SUBJECTS//,/ }"
# A subject whose own input data are unfit is skipped, logged and recorded; the others run.
requested_subjects=("${subjects[@]}")
skipped_before_staging=()
skip_exit_status=65

environment_args=(
    --config "$NEUROSNAKE_CONFIG" --subjects "${subjects[@]}"
    --path "checkout=$NEUROSNAKE_SRC/workflow" --path "site=$NEUROSNAKE_SITE"
    --attempts "$ENVIRONMENT_CHECK_ATTEMPTS" --wait "$ENVIRONMENT_CHECK_WAIT"
    --timeout "$ENVIRONMENT_CHECK_TIMEOUT"
)
if [[ -n "$HOOK" ]]; then
    environment_args+=(--path "hook=$HOOK")
fi
environment_status=0
"$py" -I "$NEUROSNAKE_SRC/workflow/lib/neurosnake/environment_check.py" "${environment_args[@]}" \
    || environment_status=$?
case "$environment_status" in
    0) ;;
    75)
        cluster_environment_unavailable ENV_STORAGE_UNAVAILABLE \
            "storage needed by the run did not answer after $ENVIRONMENT_CHECK_ATTEMPTS attempt(s); see the paths above" \
            "$job_id"
        ;;
    2)
        printf 'ERROR: the environment check found a path the job may not read; nothing was staged\n' >&2
        exit 2
        ;;
    *) warn "environment check ended with status $environment_status and was not evaluated; the preflight below still runs" ;;
esac

# Provenance state. Functions below write into provenance_dir only after the trap is installed.
provenance_initialized=0
provenance_failed=0
provenance_dir="$scratch/neurosnake_provenance/$job_key"
effective_config=""
execution_scope_record=""
submission_source_commit="unavailable"
container_names=()
declare -A container_dest=()

provenance_error() {
    local message="$*"
    provenance_failed=1
    warn "provenance: $message"
    if [[ -d "$provenance_dir" ]]; then
        printf '%s\t%s\n' "$(date -u '+%FT%TZ')" "$message" \
            >> "$provenance_dir/capture_errors.tsv" 2>/dev/null || true
    fi
    return 0
}

capture_scheduler_snapshot() {
    local phase="$1"
    local destination="$provenance_dir/scheduler_status.${phase}.txt"
    if [[ -z "$sched_id" ]]; then
        printf 'scheduler status unavailable: launcher was executed outside a scheduler job\n' > "$destination"
        return 0
    fi
    sched_status_snapshot "$sched_id" "$destination"
}

inspect_source_snapshot() {
    local source_root="$1"
    local label="$2"
    local actual_commit="unavailable"
    local dirty_status
    local is_git_repository=0

    if command -v git >/dev/null 2>&1 \
        && git -C "$source_root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        is_git_repository=1
        actual_commit="$(git -C "$source_root" rev-parse --verify HEAD 2>/dev/null \
            || printf 'unavailable')"
    fi

    case "$label" in
        submission) submission_source_commit="$actual_commit" ;;
        staged) staged_source_commit="$actual_commit" ;;
    esac
    log "$label source commit: $actual_commit"
    if [[ -n "$EXPECTED_SOURCE_COMMIT" ]]; then
        log "$label submitter-recorded commit: $EXPECTED_SOURCE_COMMIT (informational only)"
    fi
    if to_bool "$REQUIRE_CLEAN_SOURCE"; then
        (( is_git_repository )) \
            || die "$label clean-source policy requires a Git worktree: $source_root"
        dirty_status="$(git -C "$source_root" status --porcelain=v1 --untracked-files=all)"
        [[ -z "$dirty_status" ]] \
            || die "$label source checkout is dirty; publication execution requires a clean snapshot"
    fi
}

make_group_accessible() {
    local path
    for path in "$@"; do
        [[ -e "$path" ]] || continue
        chmod -R g+rwX,o-rwx "$path" || return 1
    done
}

copy_contents() {
    local src="$1"
    local dst="$2"
    [[ -d "$src" ]] || die "directory not found: $src"
    mkdir -p "$dst"
    cp -a "$src"/. "$dst"/
}

capture_source_identity() {
    local source_root="$1"
    local metadata="$provenance_dir/source_git_metadata.tsv"

    {
        printf 'field\tvalue\n'
        printf 'source_path\t%s\n' "$NEUROSNAKE_SRC"
        printf 'staged_path\t%s\n' "$source_root"
        printf 'source_manifest_scope\tgit_tracked_and_nonignored_untracked\n'
        if command -v git >/dev/null 2>&1 && git -C "$source_root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
            printf 'is_git_repository\ttrue\n'
            printf 'commit\t%s\n' "$(git -C "$source_root" rev-parse HEAD 2>/dev/null || printf 'unavailable')"
            printf 'git_tree\t%s\n' "$(git -C "$source_root" rev-parse 'HEAD^{tree}' 2>/dev/null || printf 'unavailable')"
            printf 'branch\t%s\n' "$(git -C "$source_root" symbolic-ref --short -q HEAD 2>/dev/null || printf 'DETACHED')"
            printf 'describe\t%s\n' "$(git -C "$source_root" describe --always --dirty --tags 2>/dev/null || printf 'unavailable')"
            if [[ -n "$(git -C "$source_root" status --porcelain=v1 --untracked-files=all 2>/dev/null)" ]]; then
                printf 'dirty\ttrue\n'
            else
                printf 'dirty\tfalse\n'
            fi
        else
            printf 'is_git_repository\tfalse\n'
            printf 'commit\tunavailable\ngit_tree\tunavailable\nbranch\tunavailable\ndescribe\tunavailable\ndirty\tunknown\n'
        fi
    } > "$metadata" || provenance_error "could not write source git metadata"

    if command -v git >/dev/null 2>&1 && git -C "$source_root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        git -C "$source_root" status --porcelain=v1 --untracked-files=all \
            > "$provenance_dir/source_git_status.txt" 2>&1 || \
            provenance_error "could not capture git status"
        git -C "$source_root" status --porcelain=v1 -z --untracked-files=all \
            > "$provenance_dir/source_git_status.z" 2>&1 || \
            provenance_error "could not capture NUL-delimited git status"
        git -C "$source_root" diff --binary HEAD \
            > "$provenance_dir/source_git_diff.patch" 2>&1 || \
            provenance_error "could not capture git diff"
        git -C "$source_root" submodule status --recursive \
            > "$provenance_dir/source_git_submodules.txt" 2>&1 || \
            provenance_error "could not capture git submodule state"
    fi

    # HEAD plus a dirty flag is not a content identity. Hash every Git-tracked and
    # nonignored-untracked staged source path, then hash that deterministic manifest.
    # Ignored data/caches and embedded SIF payloads are intentionally outside this
    # source identity; the containers actually exposed to rules are hashed below.
    if ! NEUROSNAKE_PROVENANCE_SOURCE="$source_root" \
        "$py" - "$provenance_dir/source_files.sha256.tsv.tmp" <<'PYPROV'
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

root = Path(os.environ["NEUROSNAKE_PROVENANCE_SOURCE"]).resolve()
destination = Path(sys.argv[1])


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


listed = subprocess.run(
    ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
    check=True,
    stdout=subprocess.PIPE,
).stdout
relative_paths = sorted(os.fsdecode(value) for value in listed.split(b"\0") if value)
records = []
for relative in relative_paths:
    path = root / relative
    if not path.exists() and not path.is_symlink():
        records.append((relative, "deleted", 0, 0, hashlib.sha256(b"DELETED").hexdigest()))
        continue
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        kind = "symlink"
        digest = hashlib.sha256(os.fsencode(os.readlink(path))).hexdigest()
    elif stat.S_ISREG(info.st_mode):
        kind = "file"
        digest = digest_file(path)
    else:
        kind = "special"
        digest = hashlib.sha256(str(info.st_rdev).encode("ascii")).hexdigest()
    records.append((relative, kind, info.st_mode & 0o7777, info.st_size, digest))

with destination.open("w", encoding="utf-8", newline="\n") as handle:
    handle.write("sha256\ttype\tmode\tsize\trelative_path_json\n")
    for relative, kind, mode, size, digest in sorted(records):
        handle.write(
            f"{digest}\t{kind}\t{mode:04o}\t{size}\t"
            f"{json.dumps(relative, ensure_ascii=True)}\n"
        )
PYPROV
    then
        provenance_error "could not hash the staged source tree"
        rm -f "$provenance_dir/source_files.sha256.tsv.tmp"
        return 0
    fi
    mv "$provenance_dir/source_files.sha256.tsv.tmp" \
        "$provenance_dir/source_files.sha256.tsv"
    (cd "$provenance_dir" && sha256sum source_files.sha256.tsv \
        > source_manifest.sha256) 2>&1 || \
        provenance_error "could not hash the source manifest"
}

capture_container_digests() {
    local phase="${1:-start}"
    local manifest aggregate
    if [[ "$phase" == start ]]; then
        manifest="$provenance_dir/container_sha256.tsv"
        aggregate="$provenance_dir/container_manifest.sha256"
    else
        manifest="$provenance_dir/container_sha256.${phase}.tsv"
        aggregate="$provenance_dir/container_manifest.${phase}.sha256"
    fi
    local name container_path resolved digest size_before size_after mtime_before mtime_after status
    local -a digest_names
    declare -A seen_names=()
    if [[ "$PROVENANCE_CONTAINERS" == none ]]; then
        digest_names=()
    elif [[ -n "$PROVENANCE_CONTAINERS" ]]; then
        read -r -a digest_names <<< "${PROVENANCE_CONTAINERS//,/ }"
    else
        digest_names=("${container_names[@]}")
    fi
    printf 'sha256\tstatus\tsize_bytes\tmtime_epoch\tcontainer\tresolved_path\n' > "$manifest"
    for name in "${digest_names[@]}"; do
        [[ -n "$name" ]] || continue
        if [[ ! "$name" =~ ^[A-Za-z0-9_.-]+$ ]]; then
            provenance_error "unsafe PROVENANCE_CONTAINERS entry: $name"
            continue
        fi
        [[ -z "${seen_names[$name]+set}" ]] || continue
        seen_names["$name"]=1
        container_path="${container_dest[$name]:-}"
        if [[ -z "$container_path" || ! -e "$container_path" ]]; then
            printf -- '-\tmissing\t-\t-\t%s\t%s\n' "$name" "${container_path:--}" >> "$manifest"
            provenance_error "selected container is missing: $name"
            continue
        fi
        resolved="$(realpath "$container_path" 2>/dev/null || printf '%s' "$container_path")"
        size_before="$(stat -Lc '%s' "$container_path" 2>/dev/null || printf 'unknown')"
        mtime_before="$(stat -Lc '%Y' "$container_path" 2>/dev/null || printf 'unknown')"
        digest="$(sha256sum "$container_path" 2>/dev/null | awk '{print $1}')" || digest=""
        size_after="$(stat -Lc '%s' "$container_path" 2>/dev/null || printf 'unknown')"
        mtime_after="$(stat -Lc '%Y' "$container_path" 2>/dev/null || printf 'unknown')"
        status=ok
        if [[ -z "$digest" ]]; then
            digest=-
            status=hash_failed
            provenance_error "SHA256 failed for container $resolved"
        elif [[ "$size_before" != "$size_after" || "$mtime_before" != "$mtime_after" ]]; then
            status=changed_during_hash
            provenance_error "container changed while being hashed: $resolved"
        fi
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$digest" "$status" "$size_after" "$mtime_after" "$name" "$resolved" >> "$manifest"
    done
    (cd "$provenance_dir" && sha256sum "$(basename "$manifest")" \
        > "$(basename "$aggregate")") 2>&1 || \
        provenance_error "could not hash the container manifest"
}

verify_container_digests() {
    capture_container_digests near_final
    if ! cmp -s "$provenance_dir/container_sha256.tsv" \
        "$provenance_dir/container_sha256.near_final.tsv"; then
        provenance_error "selected container identity changed between launcher start and exit"
    fi
}

capture_effective_config() {
    [[ -n "$effective_config" && -f "$effective_config" ]] || return 0
    cp -a "$effective_config" "$provenance_dir/config.effective.yaml" 2>/dev/null || {
        provenance_error "could not copy the effective config into provenance"
        return 0
    }
    (cd "$provenance_dir" && sha256sum config.effective.yaml \
        > config.effective.sha256) 2>&1 || \
        provenance_error "could not hash the effective config"
}

capture_launcher_context() {
    {
        printf 'field\tvalue\n'
        printf 'captured_utc\t%s\n' "$(date -u '+%FT%TZ')"
        printf 'job_id\t%s\n' "$job_id"
        printf 'host\t%s\n' "$(hostname -f 2>/dev/null || hostname)"
        printf 'scheduler\t%s\n' "$SITE_SCHEDULER"
        printf 'site_file\t%s\n' "$NEUROSNAKE_SITE"
        printf 'config\t%s\n' "$NEUROSNAKE_CONFIG"
        printf 'hook\t%s\n' "$HOOK"
        printf 'mode\t%s\n' "$MODE"
        printf 'output_dir\t%s\n' "$OUTPUT_DIR"
        printf 'subjects\t%s\nexecution_scope\t%s\n' "$SUBJECTS" "$execution_scope_record"
        printf 'requested_subjects\t%s\nskipped_before_staging\t%s\nfail_on_skip\t%s\n' \
            "${requested_subjects[*]}" "${skipped_before_staging[*]}" "$FAIL_ON_SKIP"
        printf 'expected_source_commit\t%s\nsubmission_source_commit\t%s\n' \
            "$EXPECTED_SOURCE_COMMIT" "$submission_source_commit"
        printf 'source_commit_policy\tinformational_only\nrequire_clean_source\t%s\n' \
            "$REQUIRE_CLEAN_SOURCE"
        printf 'provenance_containers\t%s\n' "${PROVENANCE_CONTAINERS:-all_launcher_containers}"
        printf 'required_fsl_version\t%s\nminimum_ptx2_version\t%s\n' \
            "$REQUIRED_FSL_VERSION" "$MINIMUM_PTX2_VERSION"
        printf 'required_mrtrix_commit\t%s\n' "$REQUIRED_MRTRIX_COMMIT"
        printf 'validate_target_parcellations\t%s\n' "$VALIDATE_TARGET_PARCELLATIONS"
        printf 'copy_back_output_dirs\t%s\n' "$COPY_BACK_OUTPUT_DIRS"
        printf 'copy_back_backend\t%s\n' "$COPY_BACK_BACKEND"
        printf 'seed_output_dir\t%s\nseed_output_dirs\t%s\n' "$SEED_OUTPUT_DIR" "$SEED_OUTPUT_DIRS"
        printf 'rerun_mrtrix_tractography\t%s\n' "$RERUN_MRTRIX_TRACTOGRAPHY"
        printf 'seed_output_scope\t%s\ninput_audit\t%s\nincremental_copyback_minutes\t%s\n' \
            "$SEED_OUTPUT_SCOPE" "$INPUT_AUDIT" "$INCREMENTAL_COPYBACK_MINUTES"
    } > "$provenance_dir/launcher_context.tsv" || \
        provenance_error "could not write launcher context"
    env | LC_ALL=C sort | awk -F= -v pattern="$SCHED_ENV_PREFIX" '$1 ~ pattern && $1 !~ /COOKIE|JWT|TOKEN|SECRET/' \
        > "$provenance_dir/scheduler_environment.txt" 2>&1 || \
        provenance_error "could not capture scheduler environment"
}

job_on_exit() {
    local scientific_status=$?
    local launcher_status
    local copy_destination=""
    trap - EXIT
    set +e
    if [[ "$provenance_initialized" == "1" ]]; then
        copy_destination="$record_dir/provenance"
        printf 'scientific_exit_status\t%s\nlauncher_exit_utc\t%s\nscheduler_phase\tlauncher_exit_before_finalization\n' \
            "$scientific_status" "$(date -u '+%FT%TZ')" > "$provenance_dir/launcher_exit.tsv"
        capture_effective_config
        if to_bool "$REQUIRE_PROVENANCE"; then
            verify_container_digests
        fi
        if to_bool "$COPY_BACK"; then
            make_group_accessible "$provenance_dir" || \
                provenance_error "could not normalize provenance permissions"
            mkdir -p "$copy_destination"
            cp -a "$provenance_dir"/. "$copy_destination"/ || \
                provenance_error "could not copy provenance to $copy_destination"
        fi
        capture_scheduler_snapshot near_final
        launcher_status="$scientific_status"
        if [[ "$scientific_status" -eq 0 ]] \
            && to_bool "$REQUIRE_PROVENANCE" \
            && [[ "$provenance_failed" != 0 ]]; then
            launcher_status=70
        fi
        printf 'scientific_exit_status\t%s\nlauncher_exit_status\t%s\nlauncher_exit_utc\t%s\nscheduler_phase\tlauncher_exit_before_finalization\nprovenance_required\t%s\nprovenance_failed\t%s\n' \
            "$scientific_status" "$launcher_status" "$(date -u '+%FT%TZ')" \
            "$REQUIRE_PROVENANCE" "$provenance_failed" \
            > "$provenance_dir/launcher_exit.tsv"
        if to_bool "$COPY_BACK"; then
            cp -a "$provenance_dir"/. "$copy_destination"/ || \
                provenance_error "could not refresh provenance at $copy_destination"
        fi
    else
        launcher_status="$scientific_status"
    fi
    site_cleanup || warn "site_cleanup failed"
    exit "$launcher_status"
}

staging_query() {
    "$py" - "$1" "$2" <<'PYSTAGING'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
kind = sys.argv[2]
for root in plan["roots"]:
    if kind == "containers" and root["kind"] == "container":
        print(f"{Path(root['destination']).name}\t{root['destination']}")
    elif kind == "input" and root["kind"] == "input":
        print(root["source"])
PYSTAGING
}

config_value() {
    "$py" - "$1" "$2" <<'PYCONFIG'
import sys

import yaml

with open(sys.argv[1]) as handle:
    node = yaml.safe_load(handle) or {}
for part in sys.argv[2].split("."):
    node = node.get(part) if isinstance(node, dict) else None
print("" if node is None else node)
PYCONFIG
}

# Preflight: no scratch or output mutation before this point.
env_validator="$NEUROSNAKE_SRC/workflow/scripts/validate_neurosnake_environment.py"
[[ -f "$env_validator" ]] || die "NeuroSnake environment validator not found: $env_validator"
validator_args=(--scope pipeline --environment-file "$NEUROSNAKE_SRC/environment.yaml")
if [[ -n "${CONDA_ENV:-}" ]]; then
    validator_args+=(--expected-prefix "$CONDA_ENV")
fi
"$py" "$env_validator" "${validator_args[@]}"
export NEUROSNAKE_ENV_VALIDATED=1

inspect_source_snapshot "$NEUROSNAKE_SRC" "submission"

stage_selector_helper="$NEUROSNAKE_SRC/workflow/scripts/config_stage_selector.py"
execution_scope_helper="$NEUROSNAKE_SRC/workflow/scripts/execution_scope.py"
"$py" "$stage_selector_helper" inspect-freesurfer "$NEUROSNAKE_CONFIG" >/dev/null
"$py" "$execution_scope_helper" inspect "$NEUROSNAKE_CONFIG" >/dev/null
scope_inspect_args=(
    inspect "$NEUROSNAKE_CONFIG"
    --extra-args "$EXTRA_SNAKEMAKE_ARGS"
    --extra-args-json "$EXTRA_SNAKEMAKE_ARGS_JSON"
)
case "$NEUROSNAKE_STRICT_CONFIRMATORY" in
    1|true|TRUE|yes|YES) scope_inspect_args+=(--strict-confirmatory) ;;
esac
execution_scope_record="$("$py" "$execution_scope_helper" "${scope_inspect_args[@]}")"

mkdir -p "$scratch/.preflight"
staging_status=0
PYTHONPATH="$NEUROSNAKE_SRC/workflow/lib" "$py" -m neurosnake.cluster_staging \
    --config "$NEUROSNAKE_CONFIG" \
    --subjects "$SUBJECTS" \
    --scratch "$scratch" \
    --checkout "$NEUROSNAKE_SRC" \
    --output-config "$scratch/.preflight/config.yaml" \
    --plan-json "$scratch/.preflight/staging.json" \
    --dry-run || staging_status=$?
if [[ "$staging_status" -ne 0 ]]; then
    printf 'ERROR: staging preflight failed with status %s; nothing was staged\n' "$staging_status" >&2
    exit 2
fi

# Input audit: headers, gradient tables and sidecars of every selected subject, before anything is
# staged. A phase pair of unequal length, a pair that is not reversed or a second transform in a
# header would otherwise stop the run after hours, or not at all. Subjects whose phase files a hook
# still has to build are audited by the run preflight on the staged data instead. A plan is the plan
# of the run, so it audits the same way.
#
# A subject whose own data fail the audit (two series of different length, an unresolved qform
# conflict and the other codes of failure_taxonomy.SUBJECT_SKIPPABLE) is skipped: logged, recorded in
# OUTPUT_DIR/.neurosnake/skipped_subjects*, never staged. The job goes on with the others and ends
# with status 65 only when no subject is left or FAIL_ON_SKIP is set. Every other finding (a missing
# or unreadable file, a cohort finding) stops the job as before.
if to_bool "$INPUT_AUDIT" && [[ "$MODE" == run || "$MODE" == touch_then_run || "$MODE" == plan ]]; then
    audit_settings="$("$py" - "$NEUROSNAKE_CONFIG" <<'PYAUDIT'
import sys

import yaml

with open(sys.argv[1]) as handle:
    config = yaml.safe_load(handle) or {}
dwi = config.get("dwi_preprocessing") or {}
pair = [str(item) for item in dwi.get("phase_pair") or []]
layout = config.get("input_layout") or {}
template = str((layout.get("custom") or {}).get("subject_dir", "{subject}/base"))
stage = template.split("{subject}", 1)[1].strip("/") if "{subject}" in template else ""
level = str((config.get("input_data") or {}).get("processing_level", "raw"))
policy = str((config.get("quality_control") or {}).get("qform_quaternion_precision", "error"))
usable = len(pair) == 2 and level == "raw" and str(layout.get("mode", "custom")) == "custom"
print("\t".join(["1" if usable else "0", *(pair if len(pair) == 2 else ["-", "-"]),
                 str(dwi.get("rpe_mode", "all")).strip().lower(), policy, stage or "-"]))
PYAUDIT
    )"
    IFS=$'\t' read -r audit_usable audit_first audit_reverse audit_rpe audit_policy audit_stage \
        <<< "$audit_settings"
    audit_root="$(staging_query "$scratch/.preflight/staging.json" input)"
    [[ "$audit_stage" != "-" ]] || audit_stage=""
    audit_subjects=()
    if [[ "$audit_usable" == 1 && -n "$audit_root" ]]; then
        for subject in "${subjects[@]}"; do
            audit_base="$audit_root/$subject${audit_stage:+/$audit_stage}"
            if compgen -G "$audit_base/$audit_first.nii*" > /dev/null \
                || compgen -G "$audit_base/${audit_first}_*.bval" > /dev/null; then
                audit_subjects+=("$subject")
            fi
        done
    fi
    if (( ${#audit_subjects[@]} )); then
        audit_status=0
        "$py" -I "$NEUROSNAKE_SRC/workflow/lib/neurosnake/input_audit.py" \
            --input-dir "$audit_root" --subjects "${audit_subjects[@]}" \
            --phase-pair "$audit_first" "$audit_reverse" --stage-dir "$audit_stage" \
            --rpe-mode "$audit_rpe" --qform-quaternion-precision "$audit_policy" \
            --tsv "$scratch/.preflight/input_audit.tsv" \
            --json "$scratch/.preflight/input_audit.json" || audit_status=$?
        if [[ "$audit_status" -eq 3 ]]; then
            skip_status=0
            PYTHONPATH="$NEUROSNAKE_SRC/workflow/lib" "$py" -m neurosnake.subject_skip from-audit \
                --audit-json "$scratch/.preflight/input_audit.json" --output-root "$OUTPUT_DIR" \
                --subjects "${subjects[@]}" --remaining-file "$scratch/.preflight/remaining_subjects.txt" \
                --detected-at job_start --mode "$MODE" --job "$job_id" \
                --source-commit "$submission_source_commit" || skip_status=$?
            if [[ "$skip_status" -eq 0 || "$skip_status" -eq "$skip_exit_status" ]]; then
                remaining_subjects=()
                while IFS= read -r subject; do
                    [[ -z "$subject" ]] || remaining_subjects+=("$subject")
                done < "$scratch/.preflight/remaining_subjects.txt"
                for subject in "${subjects[@]}"; do
                    [[ " ${remaining_subjects[*]} " == *" $subject "* ]] || skipped_before_staging+=("$subject")
                done
                if [[ "$skip_status" -eq "$skip_exit_status" ]]; then
                    printf '  nothing was staged or computed; the skip record is in %s/.neurosnake/skipped_subjects.json\n' \
                        "$OUTPUT_DIR" >&2
                    printf 'NEUROSNAKE_SKIP_SUMMARY processed=0 skipped=%s\n' "${#skipped_before_staging[@]}"
                    exit "$skip_exit_status"
                fi
                subjects=("${remaining_subjects[@]}")
                SUBJECTS="${subjects[*]}"
                audit_status=0
            fi
        fi
        if [[ "$audit_status" -ne 0 ]]; then
            printf 'ERROR: input audit failed with status %s before staging; see the table above. Nothing was staged or computed. Submit with --no-input-audit to skip this check.\n' \
                "$audit_status" >&2
            exit 2
        fi
        if (( ${#skipped_before_staging[@]} )); then
            log "Input audit passed for $(( ${#audit_subjects[@]} - ${#skipped_before_staging[@]} )) of ${#requested_subjects[@]} subject(s); ${#skipped_before_staging[@]} skipped: ${skipped_before_staging[*]}"
        else
            log "Input audit passed for ${#audit_subjects[@]} of ${#subjects[@]} subject(s)"
        fi
    else
        log "Input audit skipped before staging: no <subject>/<phase> files at the input root (a hook builds them, or the provider is not the custom raw layout); the run preflight audits the staged inputs"
    fi
fi

# Installed after preflight so that a rejected study leaves no provenance or output behind.
if to_bool "$CAPTURE_PROVENANCE"; then
    mkdir -p "$provenance_dir"
    provenance_initialized=1
fi
trap job_on_exit EXIT
if [[ "$provenance_initialized" == "1" ]]; then
    capture_launcher_context
    capture_scheduler_snapshot start
fi

command -v "$SITE_CONTAINER_RUNTIME" >/dev/null 2>&1 \
    || die "container runtime is not available: $SITE_CONTAINER_RUNTIME"
# Snakemake calls this backend "apptainer" even where only Singularity is installed.
if ! command -v apptainer >/dev/null 2>&1; then
    mkdir -p "$scratch/bin"
    ln -sf "$(command -v "$SITE_CONTAINER_RUNTIME")" "$scratch/bin/apptainer"
    export PATH="$scratch/bin:$PATH"
fi
command -v apptainer >/dev/null 2>&1 || die "apptainer/singularity is not available"

# SynthStrip ships in the FreeSurfer image; check the selected image before any data is copied.
# Images are linked into scratch, so the submitted path is the image the job uses.
selected_synthstrip_container="$("$py" "$NEUROSNAKE_SRC/workflow/scripts/brain_mask_config.py" \
    synthstrip-container "$NEUROSNAKE_CONFIG")"
if [[ -n "$selected_synthstrip_container" ]]; then
    case "$selected_synthstrip_container" in
        *://*)
            log "SynthStrip selected via runtime-resolved image: $selected_synthstrip_container"
            ;;
        *)
            [[ -e "$selected_synthstrip_container" ]] \
                || die "selected SynthStrip container not found: $selected_synthstrip_container"
            "$SITE_CONTAINER_RUNTIME" exec --cleanenv "$selected_synthstrip_container" \
                sh -c 'command -v mri_synthstrip >/dev/null 2>&1' \
                || die "selected container does not provide mri_synthstrip: $selected_synthstrip_container"
            log "Validated SynthStrip executable: $selected_synthstrip_container"
            ;;
    esac
fi

scratch_repo="$scratch/NeuroSnake"
[[ ! -e "$scratch_repo" ]] || die "scratch checkout already exists: $scratch_repo"
cp -a "$NEUROSNAKE_SRC" "$scratch_repo"
inspect_source_snapshot "$scratch_repo" "staged"
if [[ "$provenance_initialized" == "1" ]]; then
    capture_source_identity "$scratch_repo"
fi

# Snakemake writes its .snakemake/ metadata to the working directory, so enter scratch
# before running it; a home-directory cwd would fill a small quota.
cd "$scratch_repo"

effective_config="$scratch_repo/workflow/configs/_effective.yaml"
staging_plan="$scratch/staging.json"
staging_args=(
    --config "$NEUROSNAKE_CONFIG"
    --subjects "$SUBJECTS"
    --scratch "$scratch"
    --checkout "$NEUROSNAKE_SRC"
    --output-config "$effective_config"
    --plan-json "$staging_plan"
)
if [[ -n "$HOOK" ]]; then
    staging_args+=(--no-copy-subjects)
fi
PYTHONPATH="$scratch_repo/workflow/lib" "$py" -m neurosnake.cluster_staging "${staging_args[@]}" \
    || die "staging failed; see the messages above"

while IFS=$'\t' read -r name destination; do
    container_names+=("$name")
    container_dest["$name"]="$destination"
done < <(staging_query "$staging_plan" containers)
if [[ "$provenance_initialized" == "1" ]]; then
    capture_effective_config
    capture_container_digests start
fi

if [[ -n "$REQUIRED_FSL_VERSION" || -n "$REQUIRED_MRTRIX_COMMIT" ]]; then
    fsl_validator="$scratch_repo/workflow/scripts/validate_fsl_container.py"
    fsl_validation_record="$scratch/fsl_container_versions.tsv"
    [[ -s "$fsl_validator" ]] || die "FSL container validator not found: $fsl_validator"
    fsl_policy_args=()
    if [[ -n "$REQUIRED_FSL_VERSION" ]]; then
        fsl_policy_args+=(--expected-fsl "$REQUIRED_FSL_VERSION")
        fsl_policy_args+=(--minimum-ptx2 "$MINIMUM_PTX2_VERSION")
    fi
    if [[ -n "$REQUIRED_MRTRIX_COMMIT" ]]; then
        fsl_policy_args+=(--expected-mrtrix "$REQUIRED_MRTRIX_COMMIT")
    fi
    "$py" "$fsl_validator" \
        --runtime "$SITE_CONTAINER_RUNTIME" \
        "${fsl_policy_args[@]}" \
        --output "$fsl_validation_record" \
        "$(config_value "$effective_config" singularity.fsl)" \
        "$(config_value "$effective_config" singularity.mrtrix)"
    if [[ "$provenance_initialized" == "1" ]]; then
        cp -a "$fsl_validation_record" "$provenance_dir/fsl_container_versions.tsv" \
            || provenance_error "could not preserve FSL container version record"
    fi
    log "Validated container policy: FSL=${REQUIRED_FSL_VERSION:-any}, fsl-ptx2>=${MINIMUM_PTX2_VERSION:-any}, MRtrix=${REQUIRED_MRTRIX_COMMIT:-any}"
fi

if [[ "$MODE" != plan && "$MODE" != prepare ]]; then
    gpu_summary=""
    if command -v nvidia-smi >/dev/null 2>&1; then
        gpu_summary="$(nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader 2>/dev/null || true)"
        if [[ -z "$gpu_summary" ]]; then
            gpu_summary="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true)"
        fi
    fi
    if [[ -n "$gpu_summary" ]]; then
        log "GPU visible to job: $gpu_summary; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
        eddy_cuda_paths="$("$SITE_CONTAINER_RUNTIME" exec --nv --cleanenv \
            "$(config_value "$effective_config" singularity.mrtrix)" sh -c \
            'command -v eddy_cuda 2>/dev/null || find "${FSLDIR:-/usr/local/fsl}/bin" -maxdepth 1 -type f -name "eddy_cuda*" -print 2>/dev/null | sort' \
            2>/dev/null || true)"
        if [[ -n "$eddy_cuda_paths" ]]; then
            log "CUDA eddy candidate(s): $(echo "$eddy_cuda_paths" | tr '\n' ' ')"
        else
            warn "no eddy_cuda executable found in the MRtrix container; CPU fallback would explain very low throughput"
        fi
    else
        log "No NVIDIA GPU visible; NeuroSnake will use configured CPU algorithms"
    fi
fi

if [[ -n "$HOOK" ]]; then
    input_root="$(staging_query "$staging_plan" input)"
    for subject in "${subjects[@]}"; do
        dst="$scratch/Data/input/$subject"
        mkdir -p "$dst"
        hook_env=(
            "SRC=$input_root/$subject"
            "DST=$dst"
            "SUBJECT=$subject"
            "NEUROSNAKE_CONFIG=$effective_config"
            "NEUROSNAKE_CHECKOUT=$scratch_repo"
            "NEUROSNAKE_SCRATCH=$scratch"
            "NEUROSNAKE_CONTAINER_RUNTIME=$SITE_CONTAINER_RUNTIME"
        )
        if (( ${#HOOK_ENV[@]} )); then
            hook_env+=("${HOOK_ENV[@]}")
        fi
        env "${hook_env[@]}" "$HOOK" || die "hook $HOOK failed for subject $subject"
        log "Hook staged subject $subject"
    done
fi

printf '%s\t%s\t%s\t%s\n' "$job_id" "$(hostname -f 2>/dev/null || hostname)" \
    "$scratch" "$(date -u '+%FT%TZ')" >> "$(dirname "$NEUROSNAKE_JOB_FILE")/jobs.tsv"

log "Job: $job_id"
log "Scratch: $scratch"
log "Source checkout: $NEUROSNAKE_SRC"
log "Config: $NEUROSNAKE_CONFIG"
log "Mode: $MODE; subjects: $SUBJECTS"
log "Execution scope: $execution_scope_record"

if [[ -n "$SEED_OUTPUT_DIR" ]]; then
    [[ -d "$SEED_OUTPUT_DIR" ]] || die "SEED_OUTPUT_DIR not found: $SEED_OUTPUT_DIR"
    for subject in "${subjects[@]}"; do
        seed_subject="$SEED_OUTPUT_DIR/$subject"
        if [[ -d "$seed_subject" ]]; then
            if [[ -n "$SEED_OUTPUT_DIRS" ]]; then
                read -r -a seed_dirs <<< "${SEED_OUTPUT_DIRS//,/ }"
                for directory in "${seed_dirs[@]}"; do
                    [[ -n "$directory" ]] || continue
                    [[ "$directory" =~ ^[A-Za-z0-9_.-]+$ ]] \
                        || die "unsafe SEED_OUTPUT_DIRS entry: $directory"
                    [[ -d "$seed_subject/$directory" ]] \
                        || die "selected prior output directory not found: $seed_subject/$directory"
                    copy_contents "$seed_subject/$directory" \
                        "$scratch/Data/output/$subject/$directory"
                done
                log "Seeded selected prior output for $subject: $SEED_OUTPUT_DIRS"
            elif [[ "$SEED_OUTPUT_SCOPE" == pre_tractography ]]; then
                # Weighted tractography evidence stores the scratch paths of the job that made it and
                # cannot move; everything before it is reused with its timestamps.
                seeded_names=()
                for entry in "$seed_subject"/* "$seed_subject"/.[!.]*; do
                    [[ -e "$entry" || -L "$entry" ]] || continue
                    entry_name="$(basename "$entry")"
                    case "$entry_name" in
                        fsl_tract|mrtrix_tract_st|mrtrix_tract_ct|mrtrix_traversal_st|target_parcellation)
                            continue ;;
                    esac
                    if [[ -d "$entry" ]]; then
                        copy_contents "$entry" "$scratch/Data/output/$subject/$entry_name"
                    else
                        mkdir -p "$scratch/Data/output/$subject"
                        cp -a "$entry" "$scratch/Data/output/$subject/$entry_name"
                    fi
                    seeded_names+=("$entry_name")
                done
                log "Seeded pre-tractography prior output for $subject: ${seeded_names[*]:-nothing}"
            else
                log "Seeding full prior output for $subject from $seed_subject"
                copy_contents "$seed_subject" "$scratch/Data/output/$subject"
            fi
            rebase_status=0
            "$py" "$scratch_repo/workflow/scripts/rebase_seeded_output_paths.py" \
                --subject-root "$scratch/Data/output/$subject" \
                || rebase_status=$?
            if [[ "$rebase_status" -ne 0 ]]; then
                printf 'ERROR: seeded output rebasing refused or failed for %s\n' \
                    "$subject" >&2
                exit "$rebase_status"
            fi
            if to_bool "$RERUN_MRTRIX_TRACTOGRAPHY"; then
                for relative in \
                    mrtrix_tract_st \
                    mrtrix_tract_ct \
                    target_parcellation/mrtrix; do
                    candidate="$scratch/Data/output/$subject/$relative"
                    if [[ -e "$candidate" || -L "$candidate" ]]; then
                        rm -rf -- "$candidate"
                        log "Invalidated seeded MRtrix output: $candidate"
                    fi
                done
            fi
        else
            log "SEED_OUTPUT_DIR: no prior output for $subject at $seed_subject, skipping seed"
        fi
    done
fi

mkdir -p "$scratch_repo/logs"
default_profile="cpu"
if [[ "$GPU_COUNT" =~ ^[1-9][0-9]*$ ]]; then
    default_profile="gpu"
fi
profile_dir="${SNAKE_PROFILE:-$scratch_repo/profiles/singularity/$default_profile}"
cores="$(sched_cpus)"
# A plan dry-runs the DAG of the run job, so it needs the run's core count, not the plan allocation.
if [[ "$MODE" == plan && "${RUN_CPUS:-}" =~ ^[1-9][0-9]*$ ]]; then
    cores="$RUN_CPUS"
fi
if (( cores > 4 )); then
    cores=$((cores - 2))
fi

# Keep the CLI status instead of letting set -e skip copy-back on a failed run.
snakemake_status=0
walltime_seconds="" deadline_armed=no deadline_reached=no
deadline_marker="$scratch/.preflight/run_deadline_reached"
run_stop_reason="" cli_pid="" watchdog_pid="" incremental_pid=""
copyback_state_dir="$OUTPUT_DIR/.neurosnake/cluster/copyback_state"

# One record per job says whether the tree in OUTPUT_DIR is complete. A tree whose record is
# missing, "incremental", "final_copy_in_progress" or "interrupted" was not copied to the end.
write_copyback_state() {
    local state="$1" temporary
    to_bool "$COPY_BACK" || return 0
    mkdir -p "$copyback_state_dir" 2>/dev/null || return 0
    temporary="$copyback_state_dir/.$job_key.$$"
    printf '{"schema_version": "neurosnake.copyback-state.v1", "job": "%s", "state": "%s", "snakemake_status": %s, "stop_reason": "%s", "mode": "%s", "updated_at": "%s"}\n' \
        "$job_key" "$state" "$snakemake_status" "$run_stop_reason" "$MODE" \
        "$(date -u '+%FT%TZ')" > "$temporary" 2>/dev/null \
        && mv -f "$temporary" "$copyback_state_dir/$job_key.json" 2>/dev/null \
        && chmod g+rw,o-rwx "$copyback_state_dir/$job_key.json" 2>/dev/null
    return 0
}

request_run_stop() {
    [[ -n "$run_stop_reason" ]] || run_stop_reason="$1"
    if [[ -n "$cli_pid" ]] && kill -0 "$cli_pid" 2>/dev/null; then
        warn "stopping NeuroSnake ($1); results so far are copied back"
        kill -TERM "$cli_pid" 2>/dev/null || true
    fi
}
if [[ "$MODE" != prepare ]]; then
    cli_command=run
    if [[ "$MODE" == plan ]]; then
        cli_command=plan
    fi
    cli_args=(
        "$cli_command"
        --project-root "$scratch_repo"
        --config "$effective_config"
        --profile "$profile_dir"
        --cores "$cores"
        --allow-expert-snakemake-args
    )
    case "$MODE" in
        touch) cli_args+=(--touch) ;;
        touch_then_run) cli_args+=(--touch-then-run) ;;
    esac
    cli_env=(
        "PYTHONPATH=$scratch_repo/workflow/lib"
        "EXTRA_SNAKEMAKE_ARGS=$EXTRA_SNAKEMAKE_ARGS"
        "EXTRA_SNAKEMAKE_ARGS_JSON=$EXTRA_SNAKEMAKE_ARGS_JSON"
        "SNAKEMAKE_MEM_MB=$SNAKEMAKE_MEM_MB"
        "GPU_COUNT=$GPU_COUNT"
        "GPU_SLOTS=$GPU_SLOTS"
        "EDDY_MEM_MB=$EDDY_MEM_MB"
        "NEUROSNAKE_STRICT_CONFIRMATORY=$NEUROSNAKE_STRICT_CONFIRMATORY"
        "NEUROSNAKE_ENV_VALIDATED=$NEUROSNAKE_ENV_VALIDATED"
        "NEUROSNAKE_STUDY_SHA256=$STUDY_SHA256"
        "NEUROSNAKE_SKIPPED_BEFORE_STAGING=${#skipped_before_staging[@]}"
    )
    # Run deadline: the scheduler kills the whole job at its walltime, before any copy-back. When the
    # walltime is known, stop NeuroSnake (SIGTERM: Snakemake stops its jobs, the attempt is recorded)
    # RUN_DEADLINE_RESERVE before it, measured from this script's start, so copy-back still runs.
    if [[ -n "$WALLTIME" ]] && (( reserve_seconds > 0 )); then
        if walltime_seconds="$(duration_seconds "$WALLTIME")"; then
            run_deadline=$(( walltime_seconds - reserve_seconds ))
            if (( run_deadline > 0 )); then
                deadline_armed=yes
            else
                warn "run deadline not armed: reserve ${RUN_DEADLINE_RESERVE} is not shorter than walltime ${WALLTIME}"
            fi
        else
            warn "run deadline not armed: cannot read walltime ${WALLTIME} as [D-]HH:MM:SS"
        fi
    fi
    env -u SEED_OUTPUT_DIR -u TOUCH_THEN_RUN "${cli_env[@]}" "$py" -m neurosnake "${cli_args[@]}" &
    cli_pid=$!
    # A scheduler signal reaches NeuroSnake as a graceful stop: it stops Snakemake's process group,
    # records the attempt and returns, and copy-back follows.
    trap 'request_run_stop scheduler_signal' TERM INT
    if [[ "$deadline_armed" == yes ]]; then
        (
            sleep_pid=""
            trap '[[ -n "$sleep_pid" ]] && kill "$sleep_pid" 2>/dev/null; exit 0' TERM
            while (( SECONDS < run_deadline )); do
                kill -0 "$cli_pid" 2>/dev/null || exit 0
                left=$(( run_deadline - SECONDS ))
                sleep $(( left < 30 ? left : 30 )) &
                sleep_pid=$!
                wait "$sleep_pid" || true
                sleep_pid=""
            done
            kill -0 "$cli_pid" 2>/dev/null || exit 0
            kill -TERM "$cli_pid" 2>/dev/null || true
            : > "$deadline_marker" || true
            warn "run deadline reached (walltime ${WALLTIME} minus reserve ${RUN_DEADLINE_RESERVE}); stopping NeuroSnake so copy-back can finish"
        ) &
        watchdog_pid=$!
    fi
    # Finished-job outputs go to OUTPUT_DIR during the run: a stop then loses only running jobs.
    if (( INCREMENTAL_COPYBACK_MINUTES > 0 )) && to_bool "$COPY_BACK" \
        && [[ "$COPY_BACK_BACKEND" == rsync && -z "$COPY_BACK_OUTPUT_DIRS" ]] \
        && [[ "$MODE" == run || "$MODE" == touch_then_run ]]; then
        "$py" -I "$scratch_repo/workflow/scripts/incremental_copyback.py" \
            --log-glob "$scratch/Data/output/.neurosnake/attempts/*/snakemake.log" \
            --source-root "$scratch/Data/output" --destination "$OUTPUT_DIR" \
            --state-dir "$copyback_state_dir" --job "$job_key" \
            --interval "${INCREMENTAL_COPYBACK_SECONDS:-$(( INCREMENTAL_COPYBACK_MINUTES * 60 ))}" \
            --always .neurosnake &
        incremental_pid=$!
        log "Incremental copy-back started: finished-job outputs go to $OUTPUT_DIR every ${INCREMENTAL_COPYBACK_MINUTES} min"
    fi
    while :; do
        snakemake_status=0
        wait "$cli_pid" || snakemake_status=$?
        # A trapped signal interrupts wait while NeuroSnake is still stopping.
        kill -0 "$cli_pid" 2>/dev/null || break
    done
    if [[ -n "$run_stop_reason" && "$snakemake_status" -gt 128 ]]; then
        reaped=0
        wait "$cli_pid" 2>/dev/null || reaped=$?
        [[ "$reaped" -eq 127 ]] || snakemake_status="$reaped"
    fi
    cli_pid=""
    if [[ -n "$watchdog_pid" ]]; then
        kill "$watchdog_pid" 2>/dev/null || true
        wait "$watchdog_pid" 2>/dev/null || true
    fi
    if [[ -n "$incremental_pid" ]]; then
        kill -TERM "$incremental_pid" 2>/dev/null || true
        wait "$incremental_pid" 2>/dev/null || true
    fi
    if [[ -f "$deadline_marker" ]]; then
        deadline_reached=yes
        [[ -n "$run_stop_reason" ]] || run_stop_reason=run_deadline
    fi
    if [[ -n "$run_stop_reason" && "$snakemake_status" -eq 0 ]]; then
        snakemake_status=143
    fi
    if [[ "$run_stop_reason" == scheduler_signal ]]; then
        warn "the scheduler signalled the job; copying back what the grace period allows"
        write_copyback_state interrupted
    fi
fi
# Subjects the run preflight skipped on the staged data: their records are in the scratch output root.
skipped_by_cli=0
if [[ "$MODE" != prepare ]]; then
    skipped_by_cli="$(PYTHONPATH="$scratch_repo/workflow/lib" "$py" -m neurosnake.subject_skip count \
        --output-root "$scratch/Data/output" 2>/dev/null)" || skipped_by_cli=0
    [[ "$skipped_by_cli" =~ ^[0-9]+$ ]] || skipped_by_cli=0
fi
skipped_total=$(( ${#skipped_before_staging[@]} + skipped_by_cli ))
processed_total=$(( ${#requested_subjects[@]} - skipped_total ))
(( processed_total >= 0 )) || processed_total=0

# From here a signal no longer stops a run; it ends the job with a record.
trap 'write_copyback_state interrupted; exit 143' TERM INT
if [[ "$provenance_initialized" == "1" ]]; then
    printf '%s\n' "$snakemake_status" > "$provenance_dir/snakemake_exit_status.txt"
    printf 'walltime\t%s\nwalltime_seconds\t%s\nreserve_seconds\t%s\narmed\t%s\nreached\t%s\nstop_reason\t%s\n' \
        "$WALLTIME" "$walltime_seconds" "$reserve_seconds" "$deadline_armed" "$deadline_reached" \
        "$run_stop_reason" > "$provenance_dir/run_deadline.tsv"
fi

if [[ "$snakemake_status" -eq 0 ]] \
    && [[ "$MODE" != plan && "$MODE" != prepare ]] \
    && to_bool "$VALIDATE_TARGET_PARCELLATIONS"; then
    validation_status=0
    target_artifacts=()
    while IFS= read -r -d '' artifact; do
        target_artifacts+=("$artifact")
    done < <(
        find "$scratch/Data/output" -type f -name .complete \
            -path '*/target_parcellation/*/*/.complete' -printf '%h\0' \
            | sort -z
    )
    if [[ "$provenance_initialized" != "1" ]]; then
        validation_status=70
        log "Target-parcellation validation requires initialized provenance"
    else
        validation_log="$provenance_dir/target_parcellation_validation.log"
        validation_json="$provenance_dir/target_parcellation_validation.json"
        if [[ "${#target_artifacts[@]}" -eq 0 ]]; then
            validation_status=66
            printf 'No completed canonical target-parcellation artifacts were found.\n' \
                > "$validation_log"
        else
            target_random_seed="$(
                "$py" -c 'import sys, yaml; value = yaml.safe_load(open(sys.argv[1]))["random_seed"]; assert isinstance(value, int) and not isinstance(value, bool); print(value)' "$effective_config"
            )"
            "$py" "$scratch_repo/workflow/analyzes/validate_target_parcellation.py" \
                "${target_artifacts[@]}" \
                --random-seed "$target_random_seed" \
                --require-source-inputs \
                --output-json "$validation_json" \
                > "$validation_log" 2>&1 || validation_status=$?
        fi
        printf '%s\n' "$validation_status" \
            > "$provenance_dir/target_parcellation_validation_exit_status.txt"
    fi
    if [[ "$validation_status" -ne 0 ]]; then
        log "Target-parcellation validation failed with status $validation_status"
        snakemake_status="$validation_status"
    else
        log "Target-parcellation validation passed for ${#target_artifacts[@]} artifact(s)"
    fi
fi

# Keep every stochastic record even when COPY_BACK_OUTPUT_DIRS omits large tractograms.
if [[ "$provenance_initialized" == "1" ]]; then
    stochastic_record_dir="$provenance_dir/stochastic_records"
    stochastic_record_count=0
    while IFS= read -r -d '' stochastic_record; do
        relative_record="${stochastic_record#"$scratch/Data/output/"}"
        mkdir -p "$stochastic_record_dir/$(dirname "$relative_record")"
        cp -a "$stochastic_record" "$stochastic_record_dir/$relative_record"
        stochastic_record_count=$((stochastic_record_count + 1))
    done < <(
        find "$scratch/Data/output" -type f -name '*_rng.json' -print0 | sort -z
    )
    printf '%s\n' "$stochastic_record_count" \
        > "$provenance_dir/stochastic_record_count.txt"
fi

if to_bool "$COPY_BACK"; then
    mkdir -p "$OUTPUT_DIR"
    write_copyback_state final_copy_in_progress
    chmod g+rwx,o-rwx "$OUTPUT_DIR" 2>/dev/null || \
        warn "could not normalize output-root permissions: $OUTPUT_DIR"
    chmod g+s "$OUTPUT_DIR" 2>/dev/null || \
        warn "could not set group inheritance on output root: $OUTPUT_DIR"
    copy_back_sources=()
    copy_back_destinations=()
    if [[ -n "$COPY_BACK_OUTPUT_DIRS" ]]; then
        read -r -a copy_back_dirs <<< "${COPY_BACK_OUTPUT_DIRS//,/ }"
        for subject in "${subjects[@]}"; do
            for directory in "${copy_back_dirs[@]}"; do
                [[ -n "$directory" ]] || continue
                [[ "$directory" =~ ^[A-Za-z0-9_.-]+$ ]] \
                    || die "unsafe COPY_BACK_OUTPUT_DIRS entry: $directory"
                source_directory="$scratch/Data/output/$subject/$directory"
                if [[ ! -d "$source_directory" ]]; then
                    warn "selected copy-back output directory not found, not copied: $source_directory"
                    continue
                fi
                copy_back_sources+=("$source_directory")
                copy_back_destinations+=("$OUTPUT_DIR/$subject/$directory")
            done
        done
        if [[ -d "$scratch/Data/output/.neurosnake" ]]; then
            copy_back_sources+=("$scratch/Data/output/.neurosnake")
            copy_back_destinations+=("$OUTPUT_DIR/.neurosnake")
        fi
    else
        copy_back_sources+=("$scratch/Data/output")
        copy_back_destinations+=("$OUTPUT_DIR")
    fi
    if [[ "$COPY_BACK_BACKEND" == cp ]]; then
        make_group_accessible "${copy_back_sources[@]}" "$scratch_repo/logs" || \
            warn "could not normalize selected scratch outputs for group access"
    fi
    copyback_helper="$scratch_repo/workflow/scripts/sync_copyback.sh"
    [[ -f "$copyback_helper" ]] || die "copy-back helper not found: $copyback_helper"
    # Merge without --delete so concurrent batches can share one OUTPUT_DIR.
    for index in "${!copy_back_sources[@]}"; do
        bash "$copyback_helper" \
            --backend "$COPY_BACK_BACKEND" \
            --source "${copy_back_sources[$index]}" \
            --destination "${copy_back_destinations[$index]}"
    done
    bash "$copyback_helper" \
        --backend "$COPY_BACK_BACKEND" \
        --source "$scratch_repo/logs" \
        --destination "$record_dir/logs"
    cp -a "$effective_config" "$record_dir/config.effective.yaml"
    chmod g+rw,o-rwx "$record_dir/config.effective.yaml"
    cp -a "$staging_plan" "$record_dir/staging.json"
    if to_bool "$COPY_INPUT_BACK"; then
        bash "$copyback_helper" \
            --backend "$COPY_BACK_BACKEND" \
            --source "$scratch/Data/input" \
            --destination "$record_dir/input"
    fi
    if [[ -n "$run_stop_reason" ]]; then
        write_copyback_state complete_run_stopped
    elif [[ "$snakemake_status" -ne 0 ]]; then
        write_copyback_state complete_run_failed
    else
        write_copyback_state complete
    fi
    if (( skipped_total > 0 )); then
        # Copy-back merges trees: the event files of every job stay, the merged view is rebuilt here.
        PYTHONPATH="$scratch_repo/workflow/lib" "$py" -m neurosnake.subject_skip reindex \
            --output-root "$OUTPUT_DIR" > /dev/null \
            || warn "could not rebuild $OUTPUT_DIR/.neurosnake/skipped_subjects.json; the files in skipped_subjects/ are the record"
    fi
    log "Copied results and logs to $OUTPUT_DIR"
fi
trap - TERM INT

final_status="$snakemake_status"
if [[ "$snakemake_status" -ne 0 ]]; then
    log "Snakemake exited with status $snakemake_status; logs are in $record_dir"
else
    log "Done"
fi
if [[ "$MODE" != prepare ]]; then
    if [[ "$snakemake_status" -eq 0 ]] && to_bool "$FAIL_ON_SKIP" && (( skipped_total > 0 )); then
        printf 'ERROR [COHORT_SUBJECT_SKIPPED]: %s subject(s) were skipped for their own input data and FAIL_ON_SKIP is set; the other %s were processed. See %s/.neurosnake/skipped_subjects.json\n' \
            "$skipped_total" "$processed_total" "$OUTPUT_DIR" >&2
        printf '  failure class: input\n' >&2
        final_status="$skip_exit_status"
    fi
    # Last line of the job: subjects handed to the workflow and subjects skipped for their input data.
    printf 'NEUROSNAKE_SKIP_SUMMARY processed=%s skipped=%s\n' "$processed_total" "$skipped_total"
fi
exit "$final_status"

# Shared helpers for cluster/submit.sh and cluster/job.sh. Sourced, never executed.

_CLUSTER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

log() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*"
}

warn() {
    printf 'WARN: %s\n' "$*" >&2
}

die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

to_bool() {
    case "${1:-0}" in
        1|true|TRUE|yes|YES|y|Y) return 0 ;;
        *) return 1 ;;
    esac
}

# Prints a walltime-style duration in whole seconds: [D-]H:MM:SS, or a bare 0 (disabled).
# Returns 1 for any other spelling, so callers decide whether that is fatal.
duration_seconds() {
    local value="${1:-}" days=0 hours minutes seconds
    if [[ "$value" == 0 ]]; then
        printf '0\n'
        return 0
    fi
    if [[ "$value" =~ ^([0-9]+)-(.+)$ ]]; then
        days="${BASH_REMATCH[1]}"
        value="${BASH_REMATCH[2]}"
    fi
    [[ "$value" =~ ^([0-9]+):([0-5][0-9]):([0-5][0-9])$ ]] || return 1
    hours="${BASH_REMATCH[1]}" minutes="${BASH_REMATCH[2]}" seconds="${BASH_REMATCH[3]}"
    printf '%s\n' "$(( ((10#$days * 24 + 10#$hours) * 60 + 10#$minutes) * 60 + 10#$seconds ))"
}

# cluster_retry_environment CMD...: runs CMD in this shell until it succeeds, at most
# ENVIRONMENT_CHECK_ATTEMPTS times (default 4), ENVIRONMENT_CHECK_WAIT seconds apart (default 5).
# For steps that read network storage, where a stale file handle often clears on the next try.
# Sets ENVIRONMENT_ATTEMPTS_USED; returns the last status of CMD.
cluster_retry_environment() {
    local attempts="${ENVIRONMENT_CHECK_ATTEMPTS:-4}" wait_seconds="${ENVIRONMENT_CHECK_WAIT:-5}" status=0
    ENVIRONMENT_ATTEMPTS_USED=0
    while :; do
        ENVIRONMENT_ATTEMPTS_USED=$(( ENVIRONMENT_ATTEMPTS_USED + 1 ))
        status=0
        "$@" || status=$?
        (( status != 0 )) || return 0
        (( ENVIRONMENT_ATTEMPTS_USED < attempts )) || return "$status"
        warn "environment not ready (attempt $ENVIRONMENT_ATTEMPTS_USED of $attempts, status $status); trying again in ${wait_seconds}s"
        sleep "$wait_seconds"
    done
}

# cluster_environment_unavailable CODE MESSAGE: an infrastructure fault before any compute. Appends one
# line to environment_failures.tsv beside the job file (best effort) and exits 75 (EX_TEMPFAIL): the
# same job can be submitted again unchanged.
cluster_environment_unavailable() {
    local code="$1" message="$2" record=""
    printf 'ERROR [%s]: %s\n' "$code" "$message" >&2
    printf '  failure class: environment (retriable infrastructure fault, not a data or method error)\n' >&2
    printf '  nothing was staged or computed; submit the same job again\n' >&2
    if [[ -n "${NEUROSNAKE_JOB_FILE:-}" ]]; then
        record="$(dirname -- "$NEUROSNAKE_JOB_FILE")/environment_failures.tsv"
        printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u '+%FT%TZ')" "${3:-unknown}" \
            "$(hostname -f 2>/dev/null || hostname)" "$code" "$message" >> "$record" 2>/dev/null || true
    fi
    exit 75
}

# Resolves FILE, else $NEUROSNAKE_SITE, else ~/.config/neurosnake/site.sh; sources it and the scheduler adapter.
cluster_load_site() {
    local file="${1:-}"
    if [[ -z "$file" ]]; then
        file="${NEUROSNAKE_SITE:-}"
    fi
    if [[ -z "$file" ]]; then
        file="$HOME/.config/neurosnake/site.sh"
    fi
    if [[ ! -f "$file" ]]; then
        printf 'ERROR: site file not found: %s\n' "$file" >&2
        printf '       pass a site file argument, set NEUROSNAKE_SITE, or create ~/.config/neurosnake/site.sh\n' >&2
        exit 2
    fi

    # shellcheck source=/dev/null
    source "$file"

    [[ -n "${SITE_SCHEDULER:-}" ]] || die "SITE_SCHEDULER is not set in $file"
    if [[ ! "$SITE_SCHEDULER" =~ ^[a-z]+$ ]]; then
        die "SITE_SCHEDULER must be a lowercase adapter name: $SITE_SCHEDULER"
    fi
    local adapter="$_CLUSTER_DIR/schedulers/$SITE_SCHEDULER.sh"
    [[ -f "$adapter" ]] || die "unknown scheduler '$SITE_SCHEDULER': no adapter at $adapter"

    SITE_CONTAINER_RUNTIME="${SITE_CONTAINER_RUNTIME:-apptainer}"
    if ! declare -p SITE_SUBMIT_ARGS >/dev/null 2>&1; then
        SITE_SUBMIT_ARGS=()
    fi

    # shellcheck source=/dev/null
    source "$adapter"

    if ! declare -F site_cleanup >/dev/null; then
        site_cleanup() { :; }
    fi
}

# Fills {cpus} {mem_gb} {scratch_gb} {gpus} in TEMPLATE and prints the result.
cluster_render_resources() {
    local out="$1"
    out="${out//'{cpus}'/$2}"
    out="${out//'{mem_gb}'/$3}"
    out="${out//'{scratch_gb}'/$4}"
    out="${out//'{gpus}'/$5}"
    if [[ "$out" == *"{"*"}"* ]]; then
        die "unresolved placeholder in resource template: $out"
    fi
    printf '%s\n' "$out"
}

# Prints the scratch directory: SITE_SCRATCH evaluated in the job, else the adapter default.
cluster_resolve_scratch() {
    local scratch
    if [[ -n "${SITE_SCRATCH:-}" ]]; then
        scratch="$(eval "printf '%s' \"$SITE_SCRATCH\"")"
    else
        scratch="$(sched_default_scratch)"
    fi
    [[ -n "$scratch" ]] || die "scratch directory is empty; set SITE_SCRATCH"
    [[ -d "$scratch" ]] || die "scratch is not a directory: $scratch"
    printf '%s\n' "$scratch"
}

# Runs CMD... with a 30 s timeout when available, writing its output to DEST.
# Failures are recorded in DEST; the function always returns 0.
cluster_snapshot() {
    local dest="$1"
    shift
    local -a cmd=("$@")
    if command -v timeout >/dev/null 2>&1; then
        cmd=(timeout 30 "$@")
    fi
    local rc=0
    "${cmd[@]}" >"$dest" 2>&1 || rc=$?
    if (( rc != 0 )); then
        printf 'snapshot command failed (exit %s): %s\n' "$rc" "$*" >>"$dest" 2>/dev/null || true
    fi
    return 0
}

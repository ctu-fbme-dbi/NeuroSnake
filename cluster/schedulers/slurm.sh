# Experimental: tested only against a fake sbatch.
# Sourced by cluster/lib.sh.

SCHED_ENV_PREFIX='^SLURM_'

# sched_build_argv NAME RESOURCES WALLTIME JOB_FILE SCRIPT
sched_build_argv() {
    local name="$1" resources="$2" walltime="$3" job_file="$4" script="$5"
    local -a resource_args
    read -r -a resource_args <<<"$resources"
    SCHED_ARGV=(sbatch --parsable -J "$name")
    if [[ -n "${SITE_QUEUE:-}" ]]; then
        SCHED_ARGV+=(-p "$SITE_QUEUE")
    fi
    SCHED_ARGV+=(${SITE_SUBMIT_ARGS[@]+"${SITE_SUBMIT_ARGS[@]}"} "${resource_args[@]}" "--time=$walltime"
                 "--export=ALL,NEUROSNAKE_JOB_FILE=$job_file" "$script")
}

sched_parse_job_id() {
    local line
    IFS= read -r line <<<"$1" || true
    line="${line%%;*}"
    line="${line//[[:space:]]/}"
    [[ -n "$line" ]] || return 1
    printf '%s\n' "$line"
}

sched_job_id() {
    printf '%s\n' "${SLURM_JOB_ID:-}"
}

sched_cpus() {
    if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
        printf '%s\n' "$SLURM_CPUS_PER_TASK"
    else
        nproc
    fi
}

sched_default_scratch() {
    local scratch="${SLURM_TMPDIR:-${TMPDIR:-}}"
    [[ -n "$scratch" ]] || die "SLURM_TMPDIR and TMPDIR are empty; set SITE_SCRATCH"
    printf '%s\n' "$scratch"
}

# sched_status_snapshot JOBID DEST
sched_status_snapshot() {
    cluster_snapshot "$2" scontrol show job "$1"
}

# PBS Pro, OpenPBS and Torque. Sourced by cluster/lib.sh.

SCHED_ENV_PREFIX='^PBS_'

# sched_build_argv NAME RESOURCES WALLTIME JOB_FILE SCRIPT
sched_build_argv() {
    local name="$1" resources="$2" walltime="$3" job_file="$4" script="$5"
    SCHED_ARGV=(qsub -N "$name")
    if [[ -n "${SITE_QUEUE:-}" ]]; then
        SCHED_ARGV+=(-q "$SITE_QUEUE")
    fi
    SCHED_ARGV+=(${SITE_SUBMIT_ARGS[@]+"${SITE_SUBMIT_ARGS[@]}"} -l "$resources" -l "walltime=$walltime"
                 -v "NEUROSNAKE_JOB_FILE=$job_file" "$script")
}

sched_parse_job_id() {
    local line
    while IFS= read -r line; do
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        if [[ -n "$line" ]]; then
            printf '%s\n' "$line"
            return 0
        fi
    done <<<"$1"
    return 1
}

sched_job_id() {
    printf '%s\n' "${PBS_JOBID:-}"
}

sched_cpus() {
    if [[ -n "${PBS_NCPUS:-}" ]]; then
        printf '%s\n' "$PBS_NCPUS"
    elif [[ -n "${PBS_NP:-}" ]]; then
        printf '%s\n' "$PBS_NP"
    else
        nproc
    fi
}

sched_default_scratch() {
    [[ -n "${TMPDIR:-}" ]] || die "TMPDIR is empty; set SITE_SCRATCH"
    printf '%s\n' "$TMPDIR"
}

# sched_status_snapshot JOBID DEST
sched_status_snapshot() {
    cluster_snapshot "$2" qstat -f "$1"
}

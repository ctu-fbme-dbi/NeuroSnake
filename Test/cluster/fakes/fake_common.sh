# Sourced by the fake scheduler commands. Appends one JSON array per call to $FAKE_SCHED_LOG:
# the command name followed by its arguments.
fake_log_argv() {
    : "${FAKE_SCHED_LOG:?FAKE_SCHED_LOG must name the argv log file}"
    local name="$1"
    shift
    local line="[\"$name\""
    local arg
    for arg in "$@"; do
        arg="${arg//\\/\\\\}"
        arg="${arg//\"/\\\"}"
        line+=", \"$arg\""
    done
    printf '%s]\n' "$line" >>"$FAKE_SCHED_LOG"
}

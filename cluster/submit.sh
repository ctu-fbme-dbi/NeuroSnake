#!/usr/bin/env bash
# Login-node submitter: composes and validates one NeuroSnake configuration, selects subjects,
# writes the batch records and submits one scheduler job per batch. Run it from the checkout.
set -euo pipefail
umask 0007

NEUROSNAKE_SRC="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=lib.sh
source "$NEUROSNAKE_SRC/cluster/lib.sh"

usage() {
    cat <<'EOF'
Usage: cluster/submit.sh [options]

Input (give --config, or all of --dataset, --combo and --env):
  --config FILE            study YAML, copied as is
  --dataset NAME|FILE      dataset overlay: configs/datasets/NAME.yaml, or a YAML path
  --combo NAME             combo: configs/defaults/NAME.yaml, else configs/combos/NAME.yaml
  --env NAME|FILE          environment overlay: configs/environments/NAME.yaml, or a YAML path
  --site FILE              site file (default: $NEUROSNAKE_SITE, then ~/.config/neurosnake/site.sh)
  --output DIR             output_path override (absolute)
  --name PREFIX            job name prefix (default: neurosnake_<config name>)

Subjects:
  --subjects LIST|all      comma or space separated subjects, or every subject under input_path
  --random-sample N        keep N subjects drawn with random.Random(--random-seed).sample
  --random-seed S          seed for --random-sample (default: 42)
  --batch-size N           subjects per job (default: all in one job)
  --hook NAME|FILE         per-subject staging hook: cluster/hooks/NAME.sh, or a file path
  --hook-env K=V           hook environment variable; repeatable

Mode:
  --plan                   plan job (SITE_PLAN_RESOURCES, SITE_PLAN_WALLTIME)
  --prepare-only           stage the scratch tree and skip Snakemake
  --touch-only             mark seeded outputs current without running (needs --resume-from)
  --boundary NAME          execution_scope boundary, e.g. registered_masks
  --snakemake-args STR     expert Snakemake arguments, split as words
  --snakemake-args-json J  expert Snakemake arguments as a JSON list of strings
  --preview                print the batch plan and each submit command; write and submit nothing

Resume:
  --resume-from DIR        seed outputs from DIR, touch them, then run
  --seed-dirs LIST         seed only these output directories (needs --resume-from)
  --rerun-mrtrix           rerun MRtrix tractography (needs --resume-from)
  --seed-scope SCOPE       all (default) or pre_tractography: seed everything before tractography
                           and recompute tractography (needs --resume-from)

Resources:
  --cpus N                 CPUs per job (default: SITE_CPUS)
  --mem-gb N               memory in GB (default: SITE_MEM_GB)
  --scratch-gb N           scratch in GB (default: SITE_SCRATCH_GB)
  --gpus N                 GPUs per job (default: SITE_GPUS)
  --walltime T             walltime (default: SITE_WALLTIME, or SITE_PLAN_WALLTIME with --plan)
  --gpu-slots N            concurrent GPU-heavy rules
  --profile DIR            Snakemake profile directory
  --snakemake-mem-mb N     Snakemake-wide RAM budget in MiB (default: 95% of --mem-gb)
  --eddy-mem-mb N          eddy/topup rule estimate in MiB

Provenance and copy-back:
  --no-copy-back           keep results in scratch
  --copy-back-backend B    rsync or cp (default: rsync)
  --copy-back-dirs LIST    copy back only these output directories
  --copy-input-back        also copy the staged input back
  --incremental-copyback-minutes N
                           copy finished-job outputs back every N minutes during the run
                           (default: 30; 0 disables; rsync backend, full copy-back only)
  --no-input-audit         skip the input audit that runs before staging
  --fail-on-skip           end a job with exit status 65 when the audit skipped a subject of it
                           (the remaining subjects are still processed and copied back;
                           without this flag only a job with no subject left exits 65)
  --no-provenance          skip provenance capture
  --require-provenance     fail the job when provenance cannot be captured
  --require-clean-source   fail the job on a dirty checkout
  --provenance-containers LIST  containers to hash for provenance
  --require-fsl VERSION    exact FSL version required in the containers
  --min-ptx2 VERSION       minimum fsl-ptx2 package (default: 2111.8 with --require-fsl)
  --require-mrtrix COMMIT  exact MRtrix commit required in the container
  --validate-target-parcellations  validate target parcellations before copy-back
  --strict-confirmatory    apply strict confirmatory selector rules

Records:
  --stochastic MODE        uncontrolled, regression or scientific_ensemble
  --master-seed N          master seed (regression or scientific_ensemble)
  --replicate-id ID        replicate identifier (regression or scientific_ensemble)
  --scientific-run-id ID   scientific run identifier (regression or scientific_ensemble)

Exit status: 0 success, 2 rejected input or preflight, 1 submission or site failure.
EOF
}

reject() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 2
}

need_value() {
    (( $# >= 2 )) || reject "$1 needs a value"
}

site_file="" config_file="" dataset="" combo="" env_name="" subjects_arg="" output_arg="" name=""
batch_size="" random_sample=0 random_seed=42 hook_arg="" hook_env=()
plan=0 prepare_only=0 touch_only=0 resume_from="" seed_dirs="" rerun_mrtrix=0 seed_scope=all
input_audit=1 incremental_copyback_minutes=30 fail_on_skip=0
boundary="" snakemake_args="" snakemake_args_json=""
cpus="" mem_gb="" scratch_gb="" gpus="" walltime="" gpu_slots="" profile="" snakemake_mem_mb="" eddy_mem_mb=""
copy_back=1 copy_back_backend=rsync copy_back_dirs="" copy_input_back=0
capture_provenance=1 require_provenance=0 require_clean_source=0 provenance_containers=""
require_fsl="" min_ptx2="" require_mrtrix="" validate_targets=0 strict_confirmatory=0
stochastic="" master_seed="" replicate_id="" scientific_run_id=""
preview=0

while (( $# > 0 )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --site) need_value "$@"; site_file="$2"; shift 2 ;;
        --config) need_value "$@"; config_file="$2"; shift 2 ;;
        --dataset) need_value "$@"; dataset="$2"; shift 2 ;;
        --combo) need_value "$@"; combo="$2"; shift 2 ;;
        --env) need_value "$@"; env_name="$2"; shift 2 ;;
        --output) need_value "$@"; output_arg="$2"; shift 2 ;;
        --name) need_value "$@"; name="$2"; shift 2 ;;
        --subjects) need_value "$@"; subjects_arg="$2"; shift 2 ;;
        --batch-size) need_value "$@"; batch_size="$2"; shift 2 ;;
        --random-sample) need_value "$@"; random_sample="$2"; shift 2 ;;
        --random-seed) need_value "$@"; random_seed="$2"; shift 2 ;;
        --hook) need_value "$@"; hook_arg="$2"; shift 2 ;;
        --hook-env) need_value "$@"; hook_env+=("$2"); shift 2 ;;
        --plan) plan=1; shift ;;
        --prepare-only) prepare_only=1; shift ;;
        --touch-only) touch_only=1; shift ;;
        --boundary) need_value "$@"; boundary="$2"; shift 2 ;;
        --snakemake-args) need_value "$@"; snakemake_args="$2"; shift 2 ;;
        --snakemake-args-json) need_value "$@"; snakemake_args_json="$2"; shift 2 ;;
        --preview) preview=1; shift ;;
        --resume-from) need_value "$@"; resume_from="$2"; shift 2 ;;
        --seed-dirs) need_value "$@"; seed_dirs="$2"; shift 2 ;;
        --rerun-mrtrix) rerun_mrtrix=1; shift ;;
        --seed-scope) need_value "$@"; seed_scope="$2"; shift 2 ;;
        --no-input-audit) input_audit=0; shift ;;
        --fail-on-skip) fail_on_skip=1; shift ;;
        --incremental-copyback-minutes) need_value "$@"; incremental_copyback_minutes="$2"; shift 2 ;;
        --cpus) need_value "$@"; cpus="$2"; shift 2 ;;
        --mem-gb) need_value "$@"; mem_gb="$2"; shift 2 ;;
        --scratch-gb) need_value "$@"; scratch_gb="$2"; shift 2 ;;
        --gpus) need_value "$@"; gpus="$2"; shift 2 ;;
        --walltime) need_value "$@"; walltime="$2"; shift 2 ;;
        --gpu-slots) need_value "$@"; gpu_slots="$2"; shift 2 ;;
        --profile) need_value "$@"; profile="$2"; shift 2 ;;
        --snakemake-mem-mb) need_value "$@"; snakemake_mem_mb="$2"; shift 2 ;;
        --eddy-mem-mb) need_value "$@"; eddy_mem_mb="$2"; shift 2 ;;
        --no-copy-back) copy_back=0; shift ;;
        --copy-back-backend) need_value "$@"; copy_back_backend="$2"; shift 2 ;;
        --copy-back-dirs) need_value "$@"; copy_back_dirs="$2"; shift 2 ;;
        --copy-input-back) copy_input_back=1; shift ;;
        --no-provenance) capture_provenance=0; shift ;;
        --require-provenance) require_provenance=1; shift ;;
        --require-clean-source) require_clean_source=1; shift ;;
        --provenance-containers) need_value "$@"; provenance_containers="$2"; shift 2 ;;
        --require-fsl) need_value "$@"; require_fsl="$2"; shift 2 ;;
        --min-ptx2) need_value "$@"; min_ptx2="$2"; shift 2 ;;
        --require-mrtrix) need_value "$@"; require_mrtrix="$2"; shift 2 ;;
        --validate-target-parcellations) validate_targets=1; shift ;;
        --strict-confirmatory) strict_confirmatory=1; shift ;;
        --stochastic) need_value "$@"; stochastic="$2"; shift 2 ;;
        --master-seed) need_value "$@"; master_seed="$2"; shift 2 ;;
        --replicate-id) need_value "$@"; replicate_id="$2"; shift 2 ;;
        --scientific-run-id) need_value "$@"; scientific_run_id="$2"; shift 2 ;;
        *) reject "unknown argument: $1 (see --help)" ;;
    esac
done

# Flag validation. Everything here runs before any file is written.
if [[ -n "$config_file" ]]; then
    [[ -z "$dataset$combo$env_name" ]] || reject "--config cannot be combined with --dataset, --combo or --env"
else
    [[ -n "$dataset" && -n "$combo" && -n "$env_name" ]] \
        || reject "give --config FILE, or all of --dataset, --combo and --env"
    [[ "$combo" =~ ^[A-Za-z0-9_.-]+$ ]] || reject "--combo takes a name, not a path: $combo"
fi
[[ -n "$subjects_arg" ]] || reject "--subjects LIST|all is required"

mode_count=$(( plan + prepare_only + touch_only ))
(( mode_count <= 1 )) || reject "--plan, --prepare-only and --touch-only are mutually exclusive"
if [[ -n "$resume_from" ]]; then
    (( plan == 0 && prepare_only == 0 )) || reject "--resume-from cannot be combined with --plan or --prepare-only"
    [[ -d "$resume_from" ]] || reject "--resume-from is not a directory: $resume_from"
    resume_from="$(cd -- "$resume_from" && pwd)"
else
    (( touch_only == 0 )) || reject "--touch-only needs --resume-from"
    [[ -z "$seed_dirs" ]] || reject "--seed-dirs needs --resume-from"
    (( rerun_mrtrix == 0 )) || reject "--rerun-mrtrix needs --resume-from"
    [[ "$seed_scope" == all ]] || reject "--seed-scope needs --resume-from"
fi
[[ "$seed_scope" =~ ^(all|pre_tractography)$ ]] || reject "--seed-scope must be all or pre_tractography"
[[ "$seed_scope" == all || -z "$seed_dirs" ]] || reject "--seed-scope and --seed-dirs are mutually exclusive"
[[ "$incremental_copyback_minutes" =~ ^[0-9]+$ ]] \
    || reject "--incremental-copyback-minutes must be a non-negative integer"
incremental_copyback_minutes=$((10#$incremental_copyback_minutes))

[[ "$random_sample" =~ ^[0-9]+$ ]] || reject "--random-sample must be a non-negative integer"
[[ "$random_seed" =~ ^[0-9]+$ ]] || reject "--random-seed must be a non-negative integer"
if [[ -n "$batch_size" ]]; then
    [[ "$batch_size" =~ ^[1-9][0-9]*$ ]] || reject "--batch-size must be a positive integer"
fi
for value in "$cpus" "$mem_gb" "$scratch_gb" "$gpus"; do
    [[ -z "$value" || "$value" =~ ^[0-9]+$ ]] || reject "resource values must be non-negative integers: $value"
done
for value in "$gpu_slots" "$snakemake_mem_mb" "$eddy_mem_mb"; do
    [[ -z "$value" || "$value" =~ ^[1-9][0-9]*$ ]] || reject "resource values must be positive integers: $value"
done
[[ "$copy_back_backend" =~ ^(rsync|cp)$ ]] || reject "--copy-back-backend must be rsync or cp"
(( capture_provenance == 1 || require_provenance == 0 )) \
    || reject "--no-provenance cannot be combined with --require-provenance"

case "$stochastic" in
    ""|uncontrolled)
        [[ -z "$master_seed$replicate_id$scientific_run_id" ]] \
            || reject "--master-seed, --replicate-id and --scientific-run-id need --stochastic regression or scientific_ensemble"
        ;;
    regression|scientific_ensemble)
        [[ "$master_seed" =~ ^[0-9]+$ ]] || reject "--master-seed must be a non-negative integer"
        [[ "$replicate_id" =~ ^[A-Za-z0-9._-]+$ ]] || reject "--replicate-id must be a safe non-empty identifier"
        [[ "$scientific_run_id" =~ ^[A-Za-z0-9._-]+$ ]] \
            || reject "--scientific-run-id must be a safe non-empty identifier"
        ;;
    *) reject "--stochastic must be uncontrolled, regression or scientific_ensemble" ;;
esac

if [[ -n "$output_arg" ]]; then
    [[ "$output_arg" == /* ]] || reject "--output must be an absolute path"
fi
for pair in ${hook_env[@]+"${hook_env[@]}"}; do
    [[ "$pair" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || reject "--hook-env expects K=V: $pair"
done

hook_path=""
if [[ -n "$hook_arg" ]]; then
    if [[ "$hook_arg" == */* ]]; then
        [[ -f "$hook_arg" ]] || reject "hook not found: $hook_arg"
        hook_path="$(cd -- "$(dirname -- "$hook_arg")" && pwd)/$(basename -- "$hook_arg")"
    else
        [[ "$hook_arg" =~ ^[A-Za-z0-9_-]+$ ]] || reject "invalid hook name: $hook_arg"
        hook_path="$NEUROSNAKE_SRC/cluster/hooks/$hook_arg.sh"
        [[ -f "$hook_path" ]] || reject "hook not found: $hook_arg (no $hook_path)"
    fi
    [[ -x "$hook_path" ]] || reject "hook is not executable: $hook_path"
fi

# Site and environment. cluster_load_site exits 2 when the site file is missing.
site_path="${site_file:-${NEUROSNAKE_SITE:-$HOME/.config/neurosnake/site.sh}}"
cluster_load_site "$site_path"
declare -F site_activate >/dev/null || die "site file does not define site_activate()"
site_activate
site_path="$(cd -- "$(dirname -- "$site_path")" && pwd)/$(basename -- "$site_path")"

work_dir="$(mktemp -d "${TMPDIR:-/tmp}/neurosnake-submit.XXXXXX")"
trap 'rm -rf -- "$work_dir"' EXIT
work_config="$work_dir/config.yaml"

overlay_file=""
find_overlay() {
    local kind="$1" value="$2"
    case "$value" in
        */*|*.yaml|*.yml) overlay_file="$value" ;;
        *) overlay_file="$NEUROSNAKE_SRC/workflow/configs/$kind/$value.yaml" ;;
    esac
    [[ -f "$overlay_file" ]] || reject "$kind overlay not found: $value"
}

config_label=""
# SHA-256 of the study file as submitted; the frozen copy may carry overrides. The compose form has no study file.
study_sha256=""
if [[ -n "$config_file" ]]; then
    [[ -f "$config_file" ]] || reject "config file not found: $config_file"
    cp -- "$config_file" "$work_config"
    study_sha256="$(sha256sum -- "$config_file" | awk '{print $1}')" || reject "could not hash the study file"
    config_label="$(basename -- "$config_file")"
    config_label="${config_label%.yaml}"
else
    find_overlay datasets "$dataset"
    dataset_file="$overlay_file"
    find_overlay environments "$env_name"
    env_file="$overlay_file"
    if [[ -f "$NEUROSNAKE_SRC/workflow/configs/defaults/$combo.yaml" ]]; then
        combo_file="$NEUROSNAKE_SRC/workflow/configs/defaults/$combo.yaml"
    elif [[ -f "$NEUROSNAKE_SRC/workflow/configs/combos/$combo.yaml" ]]; then
        combo_file="$NEUROSNAKE_SRC/workflow/configs/combos/$combo.yaml"
    else
        reject "unknown combo: $combo (no configs/defaults/$combo.yaml or configs/combos/$combo.yaml)"
    fi
    python "$NEUROSNAKE_SRC/workflow/scripts/compose_config.py" --output "$work_config" \
        "$NEUROSNAKE_SRC/workflow/configs/base.yaml" "$dataset_file" "$env_file" \
        "$NEUROSNAKE_SRC/workflow/configs/resources.yaml" "$combo_file" \
        || reject "could not compose the overlays"
    config_label="$combo"
fi

# Overrides, applied to the temporary copy only.
boundary_name=""
if [[ -n "$boundary" ]]; then
    boundary_name="$(python "$NEUROSNAKE_SRC/workflow/scripts/execution_scope.py" validate-boundary "$boundary")" \
        || reject "invalid --boundary: $boundary"
fi
if [[ -n "$output_arg" || -n "$boundary_name" || -n "$stochastic" ]]; then
    SUBMIT_OUTPUT="$output_arg" SUBMIT_BOUNDARY="$boundary_name" SUBMIT_STOCHASTIC="$stochastic" \
    SUBMIT_MASTER_SEED="$master_seed" SUBMIT_REPLICATE_ID="$replicate_id" \
    SUBMIT_SCIENTIFIC_RUN_ID="$scientific_run_id" \
    python - "$work_config" <<'PY' || reject "could not apply the overrides"
import os
import sys

import yaml

path = sys.argv[1]
with open(path) as handle:
    config = yaml.safe_load(handle) or {}
if not isinstance(config, dict):
    sys.exit("the configuration root must be a mapping")
env = os.environ
if env["SUBMIT_OUTPUT"]:
    config["output_path"] = env["SUBMIT_OUTPUT"]
if env["SUBMIT_BOUNDARY"]:
    config["execution_scope"] = {"mode": "boundary", "boundary": env["SUBMIT_BOUNDARY"]}
mode = env["SUBMIT_STOCHASTIC"]
if mode:
    control = {"mode": mode}
    if mode != "uncontrolled":
        control.update(
            master_seed=int(env["SUBMIT_MASTER_SEED"]),
            replicate_id=env["SUBMIT_REPLICATE_ID"],
            scientific_run_id=env["SUBMIT_SCIENTIFIC_RUN_ID"],
        )
    config["stochastic_control"] = control
with open(path, "w") as handle:
    yaml.safe_dump(config, handle, sort_keys=False)
PY
fi

scope_args=(inspect "$work_config" --extra-args "$snakemake_args" --extra-args-json "$snakemake_args_json")
if (( strict_confirmatory )); then
    scope_args+=(--strict-confirmatory)
fi
python "$NEUROSNAKE_SRC/workflow/scripts/execution_scope.py" "${scope_args[@]}" >/dev/null \
    || reject "execution scope rejected the selector combination (see message above)"

validate_out="$(cd -- "$NEUROSNAKE_SRC" && PYTHONPATH="$NEUROSNAKE_SRC/workflow/lib" \
    python -m neurosnake validate --config "$work_config" --static 2>&1)" \
    || { printf '%s\n' "$validate_out" >&2; reject "static validation failed"; }

config_key() {
    python - "$work_config" "$1" <<'PY'
import sys

import yaml

with open(sys.argv[1]) as handle:
    config = yaml.safe_load(handle) or {}
value = config.get(sys.argv[2])
if not value:
    sys.exit(f"{sys.argv[2]} is not set in the configuration")
print(value)
PY
}

input_root="$(config_key input_path)"
output_path="$(config_key output_path)"
[[ "$output_path" == /* ]] || reject "output_path must be an absolute path: $output_path"
[[ "$output_path" != *,* ]] || reject "output_path cannot contain a comma (qsub -v): $output_path"

# Subject selection. --subjects all sorts naturally (sort -V).
subjects=()
if [[ "$subjects_arg" == "all" ]]; then
    [[ -d "$input_root" ]] || reject "input_path is not a directory: $input_root"
    mapfile -t subjects < <(find "$input_root" -mindepth 1 -maxdepth 1 -type d ! -name '.*' -printf '%f\n' | sort -V)
else
    read -r -a subjects <<< "${subjects_arg//,/ }" || true
fi
for subject in ${subjects[@]+"${subjects[@]}"}; do
    [[ "$subject" =~ ^[A-Za-z0-9_][A-Za-z0-9._-]*$ ]] || reject "invalid subject name: $subject"
done
(( ${#subjects[@]} > 0 )) || reject "no subjects selected under $input_root"

# Random sample: candidates must resolve as inputs (or pass the hook's --ready check), then
# random.Random(seed).sample picks the subjects.
if (( random_sample > 0 )); then
    selected="$(python - "$NEUROSNAKE_SRC/workflow/lib" "$work_config" "$hook_path" "$random_sample" "$random_seed" \
        "${subjects[@]}" <<'PY'
import os
import random
import subprocess
import sys

import yaml

lib, config_path, hook, sample, seed = sys.argv[1:6]
candidates = sys.argv[6:]
sys.path.insert(0, lib)
from neurosnake.errors import PreflightError
from neurosnake.inputs import resolve_input_cohort

with open(config_path) as handle:
    config = yaml.safe_load(handle) or {}


def ready(subject):
    if hook:
        target = os.path.join(config["input_path"], subject)
        env = dict(os.environ, NEUROSNAKE_CONFIG=config_path)
        return subprocess.run([hook, "--ready", target], stdout=subprocess.DEVNULL, env=env).returncode == 0
    settings = dict(config.get("pipeline_settings") or {}, subjects=[subject])
    try:
        resolve_input_cohort(dict(config, pipeline_settings=settings), validate_content=False)
    except PreflightError:
        return False
    return True


eligible = [subject for subject in candidates if ready(subject)]
count = min(int(sample), len(eligible))
if count < int(sample):
    print(f"WARN: {len(eligible)} subjects resolve; sampling {count}, not {sample}", file=sys.stderr)
for subject in random.Random(int(seed)).sample(eligible, count):
    print(subject)
PY
)" || reject "random sample failed"
    subjects=()
    if [[ -n "$selected" ]]; then
        mapfile -t subjects <<< "$selected"
    fi
    (( ${#subjects[@]} > 0 )) || reject "no subject resolves as input under $input_root"
fi

total=${#subjects[@]}
batch_size="${batch_size:-$total}"
num_batches=$(( (total + batch_size - 1) / batch_size ))

prefix="${name:-neurosnake_$config_label}"
prefix="${prefix//[^A-Za-z0-9_.-]/_}"

# Resources and mode.
if (( plan )); then
    template="${SITE_PLAN_RESOURCES:-}"
    default_walltime="${SITE_PLAN_WALLTIME:-}"
    [[ -n "$template" ]] || die "SITE_PLAN_RESOURCES is not set in the site file"
else
    template="${SITE_RESOURCES:-}"
    default_walltime="${SITE_WALLTIME:-}"
    [[ -n "$template" ]] || die "SITE_RESOURCES is not set in the site file"
fi
cpus_value="${cpus:-${SITE_CPUS:-}}"
mem_value="${mem_gb:-${SITE_MEM_GB:-}}"
scratch_value="${scratch_gb:-${SITE_SCRATCH_GB:-}}"
gpus_value="${gpus:-${SITE_GPUS:-}}"
for value in "$cpus_value" "$mem_value" "$scratch_value" "$gpus_value"; do
    [[ -n "$value" ]] || die "a resource value is not set: pass the flag or set the SITE_* default"
done
# Default RAM budget: 95 % of the job's memory, so Snakemake never plans more than the job holds.
if [[ -z "$snakemake_mem_mb" && "$mem_value" =~ ^[1-9][0-9]*$ ]]; then
    snakemake_mem_mb=$(( mem_value * 1024 * 95 / 100 ))
fi
if (( plan == 0 )) && [[ "$gpus_value" != 0 && "$template" != *"{gpus}"* ]]; then
    reject "$gpus_value GPU(s) requested but the site resource template has no {gpus} placeholder"
fi
p3_threads="$(PYTHONPATH="$NEUROSNAKE_SRC/workflow/lib" python - "$work_config" <<'PY'
import sys

import yaml
from neurosnake.p3_maps import p3_tckgen_threads_required

with open(sys.argv[1]) as handle:
    config = yaml.safe_load(handle) or {}
print(p3_tckgen_threads_required(config) or "")
PY
)" || reject "could not read the tckgen profile from the configuration"
if [[ -n "$p3_threads" ]]; then
    # Same reserve as cluster/job.sh: Snakemake gets cpus - 2 cores when cpus > 4.
    p3_cores="$cpus_value"
    if (( p3_cores > 4 )); then
        p3_cores=$(( p3_cores - 2 ))
    fi
    if (( p3_cores < p3_threads )); then
        reject "P3 tckgen needs exactly $p3_threads threads; --cpus $cpus_value leaves $p3_cores cores for Snakemake; run with --cpus >= $(( p3_threads + 2 ))"
    fi
fi
resources="$(cluster_render_resources "$template" "$cpus_value" "$mem_value" "$scratch_value" "$gpus_value")"
walltime_value="${walltime:-$default_walltime}"
[[ -n "$walltime_value" ]] || die "walltime is not set: pass --walltime or set the SITE_* walltime"
# job.sh stops NeuroSnake this long before the walltime so copy-back can finish (0 disables).
run_deadline_reserve="${SITE_RUN_DEADLINE_RESERVE:-02:00:00}"
duration_seconds "$run_deadline_reserve" >/dev/null \
    || die "SITE_RUN_DEADLINE_RESERVE must be [D-]HH:MM:SS or 0 (got: $run_deadline_reserve)"
if [[ "$run_deadline_reserve" != 0 ]] && ! duration_seconds "$walltime_value" >/dev/null; then
    warn "walltime $walltime_value is not [D-]HH:MM:SS: the job cannot stop NeuroSnake before it, and a wall-time kill copies nothing back"
fi

if (( plan )); then
    job_mode=plan
elif (( prepare_only )); then
    job_mode=prepare
elif (( touch_only )); then
    job_mode=touch
elif [[ -n "$resume_from" ]]; then
    job_mode=touch_then_run
else
    job_mode=run
fi

min_ptx2_value="$min_ptx2"
if [[ -n "$require_fsl" && -z "$min_ptx2" ]]; then
    min_ptx2_value=2111.8
fi
source_commit="$(git -C "$NEUROSNAKE_SRC" rev-parse HEAD 2>/dev/null || true)"

stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
record_dir="$output_path/.neurosnake/cluster/batches/$stamp"

# Values shared by every batch job file. The subject list differs per batch.
common_pairs=(
    NEUROSNAKE_SRC "$NEUROSNAKE_SRC"
    NEUROSNAKE_SITE "$site_path"
    NEUROSNAKE_CONFIG "$record_dir/config.yaml"
    HOOK "$hook_path"
    OUTPUT_DIR "$output_path"
    MODE "$job_mode"
    SEED_OUTPUT_DIR "$resume_from"
    SEED_OUTPUT_DIRS "${seed_dirs//,/ }"
    RERUN_MRTRIX_TRACTOGRAPHY "$rerun_mrtrix"
    SEED_OUTPUT_SCOPE "$seed_scope"
    INPUT_AUDIT "$input_audit"
    FAIL_ON_SKIP "$fail_on_skip"
    INCREMENTAL_COPYBACK_MINUTES "$incremental_copyback_minutes"
    COPY_BACK "$copy_back"
    COPY_BACK_BACKEND "$copy_back_backend"
    COPY_BACK_OUTPUT_DIRS "${copy_back_dirs//,/ }"
    COPY_INPUT_BACK "$copy_input_back"
    CAPTURE_PROVENANCE "$capture_provenance"
    REQUIRE_PROVENANCE "$require_provenance"
    REQUIRE_CLEAN_SOURCE "$require_clean_source"
    EXPECTED_SOURCE_COMMIT "$source_commit"
    PROVENANCE_CONTAINERS "${provenance_containers//,/ }"
    REQUIRED_FSL_VERSION "$require_fsl"
    MINIMUM_PTX2_VERSION "$min_ptx2_value"
    REQUIRED_MRTRIX_COMMIT "$require_mrtrix"
    VALIDATE_TARGET_PARCELLATIONS "$validate_targets"
    EXTRA_SNAKEMAKE_ARGS "$snakemake_args"
    EXTRA_SNAKEMAKE_ARGS_JSON "$snakemake_args_json"
    SNAKEMAKE_MEM_MB "$snakemake_mem_mb"
    GPU_COUNT "$gpus_value"
    GPU_SLOTS "$gpu_slots"
    SNAKE_PROFILE "$profile"
    NEUROSNAKE_STRICT_CONFIRMATORY "$strict_confirmatory"
    WALLTIME "$walltime_value"
    RUN_DEADLINE_RESERVE "$run_deadline_reserve"
    STUDY_SHA256 "$study_sha256"
    RUN_CPUS "$cpus_value"
)
if [[ -n "$eddy_mem_mb" ]]; then
    common_pairs+=(EDDY_MEM_MB "$eddy_mem_mb")
fi

write_job_file() {
    local file="$1" subjects_csv="$2" item
    {
        printf '%s=%q\n' SUBJECTS "$subjects_csv"
        printf '%s=%q\n' "${common_pairs[@]}"
        printf 'HOOK_ENV=('
        for item in ${hook_env[@]+"${hook_env[@]}"}; do
            printf '%q ' "$item"
        done
        printf ')\n'
    } > "$file"
    # job.sh sources this file, so only its owner may change it.
    chmod go-w -- "$file"
}

submit_command() {
    local name="$1" batch_file="$2"
    sched_build_argv "$name" "$resources" "$walltime_value" "$batch_file" "$NEUROSNAKE_SRC/cluster/job.sh"
}

printf 'Subjects: %d in %d batch(es) of up to %d\n' "$total" "$num_batches" "$batch_size"

if (( preview == 0 )); then
    mkdir -p -- "$output_path/.neurosnake/cluster/batches"
    mkdir -- "$record_dir"
    cp -- "$work_config" "$record_dir/config.yaml"
    printf 'Records: %s\n' "$record_dir"
    printf 'batch\tjob_id\tn_subjects\tcommand\n' > "$record_dir/submitted.tsv"
fi

submitted=()
for (( b = 0; b < num_batches; b++ )); do
    batch_number=$(( b + 1 ))
    batch_tag="$(printf 'batch_%02d' "$batch_number")"
    batch_subjects=("${subjects[@]:$(( b * batch_size )):$batch_size}")
    count=${#batch_subjects[@]}
    job_name="${prefix}_b$(printf '%02d' "$batch_number")_${count}s"
    job_file="$record_dir/$batch_tag.job"
    subjects_csv="${batch_subjects[*]}"

    submit_command "$job_name" "$job_file"
    command_text="$(printf '%q ' "${SCHED_ARGV[@]}")"
    command_text="${command_text% }"

    if (( preview )); then
        printf '%s %d subjects: %s\n' "$batch_tag" "$count" "$subjects_csv"
        printf '  %s\n' "$command_text"
        continue
    fi

    printf '%s\n' "${batch_subjects[@]}" > "$record_dir/$batch_tag.subjects"
    write_job_file "$job_file" "$subjects_csv"

    # The scheduler writes job stdout/stderr to the submit directory; keep them with the records.
    if ! submit_out="$(cd -- "$record_dir" && "${SCHED_ARGV[@]}")"; then
        printf '%s\tFAILED\t%s\t%s\n' "$batch_tag" "$count" "$command_text" >> "$record_dir/submitted.tsv"
        printf 'ERROR: submission of %s failed; batches submitted: %s\n' \
            "$batch_tag" "${submitted[*]:-none}" >&2
        exit 1
    fi
    if ! job_id="$(sched_parse_job_id "$submit_out")"; then
        printf '%s\tFAILED\t%s\t%s\n' "$batch_tag" "$count" "$command_text" >> "$record_dir/submitted.tsv"
        printf 'ERROR: no job id in submit output for %s: %s\n' "$batch_tag" "$submit_out" >&2
        printf 'batches submitted: %s\n' "${submitted[*]:-none}" >&2
        exit 1
    fi
    printf '%s\t%s\t%s\t%s\n' "$batch_tag" "$job_id" "$count" "$command_text" \
        >> "$record_dir/submitted.tsv"
    submitted+=("$batch_tag")
    printf '%s %s %s subjects\n' "$batch_tag" "$job_id" "$count"
done

if (( preview )); then
    if (( fail_on_skip )); then
        printf 'Fail on skip: a job that skips a subject ends with exit status 65 after the other subjects ran.\n'
    fi
    printf 'Preview only: nothing written or submitted.\n'
else
    printf 'Submitted %d batch(es).\n' "${#submitted[@]}"
fi

#!/usr/bin/env bash
# NeuroSnake diagnostic demo on the synthetic phantom.
#
# Generates the phantom when it is missing or came from another generator,
# writes the resolved config into the run directory, then plans or runs the
# pipeline through the neurosnake CLI.
#
#   bash demo/run_demo.sh              # dry run: writes dryrun.log, prints the job table
#   bash demo/run_demo.sh --execute    # run, companion FSL first-entry + FTB parity, verify, audit & agreement
#   bash demo/run_demo.sh -h           # this help
#
# Environment:
#   DEMO_DIR              phantom directory (default: demo/phantom)
#   DEMO_PROFILE          fast (default) or full.
#                         fast: ANTs registration, FSL CPU (--os2t + --stop first-entry),
#                         MRtrix traversal + two-arm first-entry; 4 cores,
#                         no FreeSurfer image or FS_LICENSE needed.
#                         full: all 3 registration backends (ants, fsl, fs/SynthMorph),
#                         FSL (--os2t + --stop), MRtrix traversal + two-arm first-entry,
#                         and MRtrix p3_native_union_stop; needs >= 18 local cores (>= 20
#                         on a cluster), freesurfer_fsl_ants.sif, and FS_LICENSE for --execute.
#   CORES                 cores for plan and --execute (default: 4 for fast, 18 for full)
#   CONTAINER_DIR         directory of .sif images (default: profiles/containers)
#   CONTAINER_SET         core (default): neurosnake-core.sif for FSL, MRtrix and ANTs;
#                         split: the per-tool images fsl, ants, bash_python,
#                         mrtrix_with_fsl and mrtrix_with_ants. Both sets use
#                         freesurfer_fsl_ants.sif in full mode (demo/container_set.py).
#   SYNTHMORPH_SIF        optional explicit .sif path for singularity.synthmorph in full mode
#                         (default: CONTAINER_DIR/synthmorph_latest.sif, else synthmorph.sif,
#                         else freesurfer_fsl_ants.sif)
#   FS_LICENSE            path to FreeSurfer license.txt (required for DEMO_PROFILE=full --execute;
#                         never fabricated automatically)
#   RUN_DIR               run directory (default: demo/runs/<UTC yyyymmddThhmmssZ>).
#   CONTAINER_RUNTIME     singularity or apptainer (default: first found on PATH)
#   DEMO_RESUME           1 = continue an existing RUN_DIR after a failure (debugging only).
#
# The data are synthetic. A pass shows the software ran. It is not evidence
# about anatomy.

set -euo pipefail

script_dir="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
repo_root="$(cd -P -- "$script_dir/.." && pwd -P)"
demo_dir="$(realpath -m "${DEMO_DIR:-$script_dir/phantom}")"
container_dir="$(realpath -m "${CONTAINER_DIR:-$repo_root/profiles/containers}")"
shared_profile="$repo_root/profiles/singularity/cpu"
profile="${DEMO_PROFILE:-fast}"
if [[ "$profile" == full ]]; then cores="${CORES:-18}"; else cores="${CORES:-4}"; fi
resume="${DEMO_RESUME:-0}"
[[ "$resume" == 0 || "$resume" == 1 ]] || { echo "ERROR: DEMO_RESUME must be 0 or 1" >&2; exit 2; }
run_dir="$(realpath -m "${RUN_DIR:-$script_dir/runs/$(date -u +%Y%m%dT%H%M%SZ)}")"
output_root="$run_dir/output"
container_set="${CONTAINER_SET:-core}"
case "$container_set" in
    core|split) ;;
    *) echo "ERROR: CONTAINER_SET must be core or split, got '$container_set'" >&2; exit 2 ;;
esac

mode="dryrun"
for arg in "$@"; do
    case "$arg" in
        --execute) mode="execute" ;;
        -h|--help) awk 'NR>1 && /^#/{sub(/^# ?/,""); print; next} NR>1{exit}' "$0"; exit 0 ;;
        *) echo "ERROR: unknown argument: $arg" >&2; exit 2 ;;
    esac
done

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

overlay_args=()
synthmorph_sif=""
fs_license_path=""
build_profile_hint="demo"
set_hint=" (or set CONTAINER_SET=split to use the per-tool images)"
if [[ "$container_set" != core ]]; then
    build_profile_hint="split"
    set_hint=" (or set CONTAINER_SET=core to use neurosnake-core.sif)"
fi
# Full mode only: the rules that the fast mode also runs keep the thread counts
# they get there on 4 cores so shared preprocessing/ANTs outputs match fast mode.
pinned_threads=()
case "$profile" in
    fast) ;;
    full)
        [[ "$cores" =~ ^[0-9]+$ ]] && (( cores >= 18 )) \
            || die "DEMO_PROFILE=full needs at least 18 cores (20 on a cluster); CORES is '$cores'"
        build_profile_hint="${build_profile_hint/#split/split-full}"
        [[ "$build_profile_hint" != demo ]] || build_profile_hint="demo-full"
        if [[ -n "${SYNTHMORPH_SIF:-}" ]]; then
            synthmorph_sif="$(realpath -m "$SYNTHMORPH_SIF")"
        elif [[ -f "$container_dir/synthmorph_latest.sif" ]]; then
            synthmorph_sif="$container_dir/synthmorph_latest.sif"
        elif [[ -f "$container_dir/synthmorph.sif" ]]; then
            synthmorph_sif="$container_dir/synthmorph.sif"
        else
            synthmorph_sif="$container_dir/freesurfer_fsl_ants.sif"
        fi
        if [[ -n "${FS_LICENSE:-}" ]]; then
            fs_license_path="$(realpath -m "$FS_LICENSE")"
        fi
        pinned_threads=(
            denoise_mri3=4 bias_correction_mri3=4 eddy_and_topup_singleshell=4
            t1_bias_correction_ants=4
            t1_brain_correction_with_mask_ants=4 mni_to_t1_ants=4 rigid_t1_2dwi_ants=4
            fod_mrtrix_ss=4
        )
        ;;
    *) die "DEMO_PROFILE must be fast or full, got '$profile'" ;;
esac

command -v snakemake >/dev/null 2>&1 \
    || die "snakemake not found; activate the neurosnake conda environment first"

# Role -> image file of the chosen set; containers.json records the role names.
mapfile -t image_pairs < <(python "$script_dir/container_set.py" \
    --container-dir "$container_dir" --set "$container_set" --profile "$profile")
mapfile -t image_placeholders < <(python "$script_dir/container_set.py" \
    --container-dir "$container_dir" --set "$container_set" --profile "$profile" --placeholders)
(( ${#image_pairs[@]} > 0 )) || die "no images resolved for CONTAINER_SET=$container_set"
declare -a image_files=()
declare -A seen_image=()
fsl_image=""
for pair in "${image_pairs[@]}"; do
    file="${pair#*=}"
    [[ "${pair%%=*}" != fsl ]] || fsl_image="$file"
    if [[ -z "${seen_image[$file]+x}" ]]; then
        seen_image["$file"]=1
        image_files+=("$file")
    fi
done

container_runtime="${CONTAINER_RUNTIME:-}"
if [[ -z "$container_runtime" ]]; then
    for candidate in singularity apptainer; do
        if command -v "$candidate" >/dev/null 2>&1; then
            container_runtime="$candidate"
            break
        fi
    done
fi
if [[ -z "$container_runtime" ]]; then
    # The dry run never starts a container, so it does not need a runtime.
    [[ "$mode" == dryrun ]] \
        || die "no container runtime found; install singularity or apptainer, or set CONTAINER_RUNTIME"
    container_runtime="singularity"
fi
case "$container_runtime" in
    singularity|apptainer) ;;
    *) die "CONTAINER_RUNTIME must be singularity or apptainer, got '$container_runtime'" ;;
esac

images_ready() {
    command -v "$container_runtime" >/dev/null 2>&1 || return 1
    local image
    for image in "${image_files[@]}"; do
        [[ -f "$image" ]] || return 1
    done
    if [[ "$profile" == full ]]; then
        [[ -f "$synthmorph_sif" ]] || return 1
        [[ -n "$fs_license_path" && -f "$fs_license_path" && -r "$fs_license_path" ]] || return 1
    fi
}

if [[ "$mode" == execute ]]; then
    # Fail before the phantom is touched or any output is written.
    command -v "$container_runtime" >/dev/null 2>&1 \
        || die "$container_runtime not found on PATH"
    for image in "${image_files[@]}"; do
        [[ -f "$image" ]] \
            || die "missing container $image (CONTAINER_SET=$container_set); build with: bash workflow/scripts/build_containers.sh --profile $build_profile_hint$set_hint"
    done
    if [[ "$profile" == full ]]; then
        [[ -f "$synthmorph_sif" ]] \
            || die "missing SynthMorph container $synthmorph_sif"
        [[ -n "$fs_license_path" ]] \
            || die "DEMO_PROFILE=full --execute requires FS_LICENSE; set: export FS_LICENSE=/path/to/license.txt"
        [[ -f "$fs_license_path" && -r "$fs_license_path" ]] \
            || die "FS_LICENSE is not a readable file: $fs_license_path (export FS_LICENSE=/path/to/license.txt)"
    fi
    if [[ "$resume" != 1 && -n "$(find "$output_root" -mindepth 1 -print -quit 2>/dev/null)" ]]; then
        die "$output_root already holds files; each --execute needs a fresh RUN_DIR (choose another RUN_DIR or remove this one)"
    fi
fi

echo "[demo] phantom: $demo_dir"
python "$script_dir/make_phantom.py" --output "$demo_dir" --if-stale

# Created before the plan: the output directory is bound into the containers.
mkdir -p "$output_root"
echo "[demo] run directory: $run_dir"

resolved="$run_dir/config.resolved.yaml"
python "$script_dir/render_config.py" "$script_dir/config_demo.yaml" "$resolved" \
    "DEMO_DIR=$demo_dir" \
    "DEMO_OUTPUT=$output_root" \
    "CONTAINER_RUNTIME=$container_runtime" \
    "NEUROSNAKE_ROOT=$repo_root" \
    "${image_placeholders[@]}"
image_placeholder_names='IMAGE_(FSL|ANTS|BASH_PYTHON|MRTRIX_WITH_FSL|MRTRIX_WITH_ANTS|FREESURFER_FSL_ANTS)'
if leftover="$(grep -E "DEMO_DIR|DEMO_OUTPUT|CONTAINER_RUNTIME|NEUROSNAKE_ROOT|$image_placeholder_names" "$resolved")"; then
    die "unresolved placeholder in $resolved: $leftover"
fi

if [[ "$profile" == full ]]; then
    resolved_full="$run_dir/config_full.resolved.yaml"
    python "$script_dir/render_config.py" "$script_dir/config_demo_full.yaml" "$resolved_full" \
        "DEMO_DIR=$demo_dir" \
        "DEMO_OUTPUT=$output_root" \
        "CONTAINER_RUNTIME=$container_runtime" \
        "NEUROSNAKE_ROOT=$repo_root" \
        "SYNTHMORPH_SIF=$synthmorph_sif" \
        "FS_LICENSE_PATH=$fs_license_path" \
        "${image_placeholders[@]}"
    if leftover_full="$(grep -E "DEMO_DIR|DEMO_OUTPUT|CONTAINER_RUNTIME|NEUROSNAKE_ROOT|SYNTHMORPH_SIF|FS_LICENSE_PATH|$image_placeholder_names" "$resolved_full")"; then
        die "unresolved placeholder in $resolved_full: $leftover_full"
    fi
    overlay_args=(--overlay "$resolved_full")
fi

neurosnake_cli() {
    PYTHONPATH="$repo_root/workflow/lib" python -m neurosnake "$@"
}

preflight_flags=(--static-validation)
if [[ "$mode" == execute ]] || { [[ "$mode" == dryrun ]] && images_ready; }; then
    preflight_flags=()
fi

plan() {
    echo "[demo] planning the run (neurosnake plan)"
    if ! neurosnake_cli plan --config "$resolved" ${overlay_args[@]+"${overlay_args[@]}"} \
        --project-root "$repo_root" \
        --profile "$shared_profile" --cores "$cores" \
        ${preflight_flags[@]+"${preflight_flags[@]}"} \
        --save "$run_dir/plan.json" > "$run_dir/dryrun.log" 2>&1; then
        tail -n 40 "$run_dir/dryrun.log" >&2
        die "dry run failed; full log: $run_dir/dryrun.log"
    fi
    python -c 'import json, sys
with open(sys.argv[1], encoding="utf-8") as handle:
    print(json.load(handle)["dry_run_output"], end="")' "$run_dir/plan.json" >> "$run_dir/dryrun.log"
    echo "[demo] job stats (full plan: $run_dir/dryrun.log)"
    awk '/^Job stats:/{p=1} p && /^$/{exit} p' "$run_dir/dryrun.log"
}

if [[ "$mode" == dryrun ]]; then
    plan
    echo "[demo] dry run complete. To run it: bash demo/run_demo.sh --execute"
    exit 0
fi

plan
container_pairs=("${image_pairs[@]}")
if [[ "$profile" == full ]]; then
    container_pairs+=("synthmorph=$synthmorph_sif")
fi
python "$script_dir/record_containers.py" --output "$run_dir/containers.json" "${container_pairs[@]}"

raw_binds=("$repo_root" "$demo_dir" "$output_root" "$run_dir")
if [[ "$profile" == full && -n "$fs_license_path" ]]; then
    raw_binds+=("$(dirname "$fs_license_path")")
    export APPTAINERENV_FS_LICENSE="$fs_license_path"
    export SINGULARITYENV_FS_LICENSE="$fs_license_path"
fi
mapfile -t bind_paths < <(printf '%s\n' "${raw_binds[@]}" | awk '!seen[$0]++')
bind_csv="$(IFS=,; printf '%s' "${bind_paths[*]}")"
export APPTAINER_BIND="$bind_csv"
export SINGULARITY_BIND="$bind_csv"

run_profile_dir="$run_dir/profile"
mkdir -p "$run_profile_dir"
python -c 'import sys
import yaml
source, target, pinned, *binds = sys.argv[1:]
with open(source, encoding="utf-8") as handle:
    profile = yaml.safe_load(handle)
profile["apptainer-args"] = " ".join(["--cleanenv", *(f"-B {path}" for path in binds)])
if pinned:
    profile["set-threads"] = {name: int(value) for name, value in
                              (item.split("=") for item in pinned.split())}
with open(target, "w", encoding="utf-8") as handle:
    yaml.safe_dump(profile, handle, sort_keys=True)' \
    "$shared_profile/config.yaml" "$run_profile_dir/config.yaml" \
    "${pinned_threads[*]+${pinned_threads[*]}}" "${bind_paths[@]}"

start_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
if [[ "$resume" == 1 && -f "$run_dir/snakemake.log" ]]; then
    mv "$run_dir/snakemake.log" "$run_dir/snakemake.attempt-$(date -u +%Y%m%dT%H%M%SZ).log"
    echo "[demo] RESUMING an existing run directory (debugging only; not a clean run)"
fi
start_epoch="$(date +%s)"
echo "[demo] executing with $cores cores ($container_runtime) via neurosnake run"
run_status=0
run_stdout="$run_dir/run.out"
rm -f "$run_dir/attempt.txt"
neurosnake_cli run --config "$resolved" ${overlay_args[@]+"${overlay_args[@]}"} \
    --project-root "$repo_root" \
    --profile "$run_profile_dir" --cores "$cores" \
    ${preflight_flags[@]+"${preflight_flags[@]}"} 2>&1 | tee "$run_stdout" \
    || run_status=$?
end_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
elapsed=$(( $(date +%s) - start_epoch ))
attempt_dir="$(sed -n 's/^Attempt: //p' "$run_stdout" | tail -n 1)"
if [[ -n "$attempt_dir" && -f "$attempt_dir/snakemake.log" ]]; then
    cp "$attempt_dir/snakemake.log" "$run_dir/snakemake.log"
    printf '%s\n' "$attempt_dir" > "$run_dir/attempt.txt"
else
    echo "[demo] WARNING: no attempt record was written; the audit will report the missing log" >&2
fi

companion_bind_args=()
for bp in "${bind_paths[@]}"; do
    companion_bind_args+=(--bind "$bp")
done

echo "[demo] running additive FSL first-entry (--stop) companion"
fsl_fe_start="$(date +%s)"
fsl_fe_status=0
python "$script_dir/run_fsl_first_entry.py" \
    --subject-root "$output_root/demo" \
    --container "$fsl_image" \
    --runtime "$container_runtime" \
    "${companion_bind_args[@]}" \
    --summary-json "$run_dir/fsl_first_entry_summary.json" \
    || fsl_fe_status=$?
fsl_fe_elapsed=$(( $(date +%s) - fsl_fe_start ))
if (( fsl_fe_status != 0 )); then
    echo "[demo] WARNING: run_fsl_first_entry.py exited with status $fsl_fe_status" >&2
fi

echo "[demo] checking FSL find_the_biggest parity"
ftb_start="$(date +%s)"
ftb_status=0
python "$script_dir/check_find_the_biggest.py" \
    --subject-root "$output_root/demo" \
    --container "$fsl_image" \
    --runtime "$container_runtime" \
    --require-measured-container \
    "${companion_bind_args[@]}" \
    --output-json "$run_dir/find_the_biggest_parity.json" \
    --output-md "$run_dir/find_the_biggest_parity.md" \
    || ftb_status=$?
ftb_elapsed=$(( $(date +%s) - ftb_start ))
if (( ftb_status != 0 )); then
    echo "[demo] WARNING: check_find_the_biggest.py exited with status $ftb_status" >&2
fi

resumed_json=false
[[ "$resume" == 1 ]] && resumed_json=true
printf '{\n  "start_utc": "%s",\n  "end_utc": "%s",\n  "elapsed_seconds": %d,\n  "snakemake_exit_status": %d,\n  "resumed": %s,\n  "companion_seconds": {\n    "fsl_first_entry": %d,\n    "find_the_biggest": %d\n  },\n  "companion_exit_status": {\n    "fsl_first_entry": %d,\n    "find_the_biggest": %d\n  }\n}\n' \
    "$start_utc" "$end_utc" "$elapsed" "$run_status" "$resumed_json" \
    "$fsl_fe_elapsed" "$ftb_elapsed" "$fsl_fe_status" "$ftb_status" > "$run_dir/timing.json"

echo "[demo] neurosnake run exit status $run_status; verifying"
verify_status=0
python "$script_dir/verify_demo.py" --demo-dir "$demo_dir" --output-root "$output_root" \
    --run-dir "$run_dir" --profile "$profile" || verify_status=$?

audit_status=0
python "$script_dir/audit_summary.py" --run-dir "$run_dir" --demo-dir "$demo_dir" \
    --output-root "$output_root" --profile "$profile" || audit_status=$?
if (( audit_status != 0 )); then
    echo "[demo] WARNING: audit summary failed (exit $audit_status); see the messages above" >&2
fi
echo "[demo] summary: $run_dir/demo_audit_summary.md"

agreement_status=0
python "$script_dir/compute_demo_agreement.py" --run-dir "$run_dir" --demo-dir "$demo_dir" \
    --output-root "$output_root" --profile "$profile" || agreement_status=$?
if (( agreement_status != 0 )); then
    echo "[demo] WARNING: cross-factor agreement failed (exit $agreement_status); see the messages above" >&2
fi

if (( verify_status != 0 )); then
    exit "$verify_status"
fi
if (( fsl_fe_status != 0 )); then
    exit "$fsl_fe_status"
fi
if (( ftb_status != 0 )); then
    exit "$ftb_status"
fi
if (( agreement_status != 0 )); then
    exit "$agreement_status"
fi
exit "$run_status"

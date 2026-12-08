#!/usr/bin/env bash
# Raw HCP diffusion: stages SRC/base without hcp_preprocessed, merges split runs, synthesises T1.
# Usage: hcp_raw.sh [--ready SRC_DIR]
# Knobs (env): HCP_DEREF_SYMLINKS=0, HCP_MERGE_DWI=1, HCP_PREPARE_T1=1, HCP_SEED_OUTPUT_DIRS=
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/hcp_common.sh"

raw_subject_ready() {
    local subject_dir="$1"
    local base="$subject_dir/base"
    local phase
    local -a phases=()
    [[ -d "$base" ]] || base="$subject_dir"
    IFS=', ' read -r -a phases <<< "$(hcp_phase_pair)"
    for phase in "${phases[@]}"; do
        if [[ -f "$base/$phase.nii.gz" && -f "$base/$phase.bval" && -f "$base/$phase.bvec" ]]; then
            continue
        fi
        compgen -G "$base/${phase}_*.nii.gz" > /dev/null || return 1
    done
    [[ -f "$base/T1.nii.gz" || -f "$base/T1w_MPR1.nii.gz" || -f "$base/T1w_MPR2.nii.gz" ]] || return 1
}

stage_raw() {
    local base="$DST/base"
    local entry
    local -a cp_args=(-a)
    if to_bool "${HCP_DEREF_SYMLINKS:-0}"; then
        cp_args=(-aL)
    fi
    mkdir -p "$base"
    if [[ -d "$SRC/base" ]]; then
        while IFS= read -r -d '' entry; do
            [[ "$(basename "$entry")" == "hcp_preprocessed" ]] && continue
            cp "${cp_args[@]}" "$entry" "$base/"
        done < <(find "$SRC/base" -mindepth 1 -maxdepth 1 -print0)
        log "Staged raw HCP base for $SUBJECT (excluded base/hcp_preprocessed)"
    else
        cp "${cp_args[@]}" "$SRC"/. "$base"/
    fi
}

# Warn if the configured phase pair does not match the staged filenames.
validate_phase_pair() {
    local base="$1" first="$2" second="$3"
    if [[ ! -e "$base/$first.nii.gz" || ! -e "$base/$second.nii.gz" ]]; then
        warn "phase pair ${first}/${second} not found in $base (present: $(find "$base" -maxdepth 1 -type f -name '*.nii.gz' -printf '%f ' 2>/dev/null))"
    fi
}

merge_phases() {
    local base="$DST/base"
    local phase fsl_image
    local -a phases=()
    IFS=', ' read -r -a phases <<< "$(hcp_phase_pair)"
    [[ "${#phases[@]}" -eq 2 ]] || die "dwi_preprocessing.phase_pair must contain exactly two phases"
    validate_phase_pair "$base" "${phases[0]}" "${phases[1]}"
    if to_bool "${HCP_MERGE_DWI:-1}"; then
        local needs_merge=0
        for phase in "${phases[@]}"; do
            [[ -f "$base/$phase.nii.gz" && -f "$base/$phase.bval" && -f "$base/$phase.bvec" ]] || needs_merge=1
        done
        if (( needs_merge )); then
            fsl_image="$(hook_config_get singularity.fsl)"
            [[ -n "$fsl_image" ]] || die "singularity.fsl is not set in $NEUROSNAKE_CONFIG"
            log "Merging raw HCP DWI runs in scratch for $SUBJECT"
            "$NEUROSNAKE_CONTAINER_RUNTIME" exec --cleanenv \
                --bind "$NEUROSNAKE_SCRATCH:$NEUROSNAKE_SCRATCH" \
                "$fsl_image" python3 "$NEUROSNAKE_CHECKOUT/scripts/concat_hcp_dwi.py" \
                "$base" --phases "${phases[@]}"
        fi
    fi
    for phase in "${phases[@]}"; do
        for extension in nii.gz bval bvec; do
            [[ -f "$base/$phase.$extension" ]] || die "missing merged input: $base/$phase.$extension"
        done
    done
}

prepare_t1() {
    local base="$DST/base"
    local name candidate=""
    if [[ ! -e "$base/T1.nii.gz" ]]; then
        for name in T1w_MPR1.nii.gz T1w_MPR2.nii.gz; do
            if [[ -f "$base/$name" ]]; then
                candidate="$name"
                break
            fi
        done
        [[ -n "$candidate" ]] || die "no T1.nii.gz or T1w_MPR1/2.nii.gz found in $base"
        ln -s "$candidate" "$base/T1.nii.gz"
        log "Prepared T1.nii.gz -> $candidate for $SUBJECT"
    fi
    if [[ ! -e "$base/T1.json" ]]; then
        printf '{}\n' > "$base/T1.json"
    fi
}

if [[ "${1:-}" == "--ready" ]]; then
    if raw_subject_ready "${2:?--ready needs SRC_DIR}"; then
        exit 0
    fi
    exit 1
fi

hcp_require_contract
stage_raw
merge_phases
if to_bool "${HCP_PREPARE_T1:-1}"; then
    prepare_t1
fi
hook_seed_outputs

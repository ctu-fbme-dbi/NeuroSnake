#!/usr/bin/env bash
# HCP minimally preprocessed input, curated NeuroSnake layout (base/hcp_preprocessed) or official HCP layout.
# Usage: hcp_preprocessed.sh [--ready SRC_DIR]
# Knobs (env): HCP_SOURCE_LAYOUT=auto|neurosnake|official, HCP_STAGE_DIRS (default base, plus bedpostx_gpu when
# reuse is on), HCP_PREPROCESSED_DWI_RELPATH=T1w/Diffusion, HCP_PREPROCESSED_T1_RELPATH=T1w/T1w_acpc_dc_restore.nii.gz,
# HCP_BEDPOSTX_RELPATH, HCP_REUSE_BEDPOSTX (default: input_data.hcp_preprocessed.reuse_bedpostx), HCP_SEED_OUTPUT_DIRS.
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/hcp_common.sh"

SAMPLE_FILES=(
    merged_th1samples.nii.gz merged_ph1samples.nii.gz merged_f1samples.nii.gz
    merged_th2samples.nii.gz merged_ph2samples.nii.gz merged_f2samples.nii.gz
    merged_th3samples.nii.gz merged_ph3samples.nii.gz merged_f3samples.nii.gz
)
OFFICIAL_BEDPOSTX_FILES=(
    merged_th1samples.nii.gz merged_ph1samples.nii.gz merged_f1samples.nii.gz
    mean_f1samples.nii.gz dyads1.nii.gz
)

hcp_layout() {
    local src="$1"
    local layout="${HCP_SOURCE_LAYOUT:-auto}"
    if [[ "$layout" == auto ]]; then
        if [[ -d "$src/base/hcp_preprocessed" ]]; then
            layout=neurosnake
        else
            layout=official
        fi
    fi
    printf '%s\n' "$layout"
}

hcp_stage_dirs() {
    local reuse
    reuse="$(hcp_reuse_bedpostx)"
    if [[ -n "${HCP_STAGE_DIRS:-}" ]]; then
        printf '%s\n' "$HCP_STAGE_DIRS"
    elif to_bool "$reuse"; then
        printf 'base,bedpostx_gpu\n'
    else
        printf 'base\n'
    fi
}

copy_curated_base() {
    [[ -d "$SRC/base/hcp_preprocessed" ]] || die "curated HCP input is missing: $SRC/base/hcp_preprocessed"
    [[ -f "$SRC/base/T1.nii.gz" ]] || die "curated HCP input is missing: $SRC/base/T1.nii.gz"
    mkdir -p "$DST/base/hcp_preprocessed"
    cp -aL "$SRC/base/hcp_preprocessed"/. "$DST/base/hcp_preprocessed"/
    cp -aL "$SRC/base/T1.nii.gz" "$DST/base/T1.nii.gz"
    if [[ -f "$SRC/base/T1.json" ]]; then
        cp -aL "$SRC/base/T1.json" "$DST/base/T1.json"
    fi
}

stage_neurosnake() {
    local directory name reuse staged_base=0
    local -a stage_dirs=()
    local dst_hcp="$DST/base/hcp_preprocessed"
    IFS=', ' read -r -a stage_dirs <<< "$(hcp_stage_dirs)"
    for directory in "${stage_dirs[@]}"; do
        [[ "$directory" =~ ^[A-Za-z0-9_.-]+$ ]] || die "unsafe HCP_STAGE_DIRS entry: $directory"
        [[ -d "$SRC/$directory" ]] || die "selected HCP subject directory not found: $SRC/$directory"
        if [[ "$directory" == base ]]; then
            staged_base=1
            copy_curated_base
        else
            mkdir -p "$DST/$directory"
            cp -aL "$SRC/$directory"/. "$DST/$directory"/
        fi
    done
    (( staged_base )) || die "HCP_STAGE_DIRS must include base"
    for name in data.nii.gz bvals bvecs nodif_brain_mask.nii.gz import_manifest.json; do
        [[ -f "$dst_hcp/$name" ]] || die "curated HCP input is missing: $dst_hcp/$name"
    done
    reuse="$(hcp_reuse_bedpostx)"
    if to_bool "$reuse"; then
        [[ -d "$DST/bedpostx_gpu" ]] || die "HCP_REUSE_BEDPOSTX=1 requires bedpostx_gpu in HCP_STAGE_DIRS"
        # A copied hcp_bedpostx directory would make ln place the link inside it; the reused copy wins.
        rm -rf "$dst_hcp/hcp_bedpostx"
        ln -sfn ../../bedpostx_gpu "$dst_hcp/hcp_bedpostx"
    fi
    log "Staged curated NeuroSnake HCP directories for $SUBJECT: $(hcp_stage_dirs)"
}

stage_official() {
    local dwi_src="$SRC/${HCP_PREPROCESSED_DWI_RELPATH:-T1w/Diffusion}"
    local t1_src="$SRC/${HCP_PREPROCESSED_T1_RELPATH:-T1w/T1w_acpc_dc_restore.nii.gz}"
    local dst_hcp="$DST/base/hcp_preprocessed"
    local bedpost_source="" candidate name reuse
    local -a candidates=()
    [[ -d "$dwi_src" ]] || die "official HCP DWI directory not found: $dwi_src"
    [[ -f "$t1_src" ]] || die "official HCP T1w image not found: $t1_src"
    for name in data.nii.gz bvals bvecs nodif_brain_mask.nii.gz; do
        [[ -f "$dwi_src/$name" ]] || die "required official HCP file not found: $dwi_src/$name"
    done
    mkdir -p "$dst_hcp"
    cp -aL "$dwi_src/data.nii.gz" "$dwi_src/bvals" "$dwi_src/bvecs" "$dwi_src/nodif_brain_mask.nii.gz" "$dst_hcp/"
    cp -aL "$t1_src" "$DST/base/T1.nii.gz"
    printf '{}\n' > "$DST/base/T1.json"
    for name in grad_dev.nii.gz eddylogs QUAD; do
        if [[ -e "$dwi_src/$name" ]]; then
            cp -aL "$dwi_src/$name" "$dst_hcp/"
        fi
    done

    reuse="$(hcp_reuse_bedpostx)"
    if to_bool "$reuse"; then
        if [[ -n "${HCP_BEDPOSTX_RELPATH:-}" ]]; then
            candidates+=("$SRC/$HCP_BEDPOSTX_RELPATH")
        fi
        candidates+=("$SRC/T1w/Diffusion.bedpostX" "$dwi_src/bedpostX" "$dwi_src/bedpostx")
        for candidate in "${candidates[@]}"; do
            if [[ -d "$candidate" ]]; then
                bedpost_source="$candidate"
                break
            fi
        done
        [[ -n "$bedpost_source" ]] || die "HCP_REUSE_BEDPOSTX=1 but no BedpostX directory was found for $SUBJECT"
        for name in "${OFFICIAL_BEDPOSTX_FILES[@]}"; do
            [[ -f "$bedpost_source/$name" ]] || die "required official HCP BedpostX file not found: $bedpost_source/$name"
        done
        cp -aL "$bedpost_source" "$dst_hcp/hcp_bedpostx"
    fi

    python - "$dst_hcp/import_manifest.json" "$SUBJECT" "$dwi_src" "$t1_src" "$bedpost_source" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

output, subject, dwi, t1, bedpostx = sys.argv[1:]
payload = {
    "schema_version": 1,
    "source": "Human Connectome Project minimally preprocessed diffusion data",
    "subject": subject,
    "dwi_source": str(Path(dwi).resolve()),
    "t1_source": str(Path(t1).resolve()),
    "bedpostx_source": str(Path(bedpostx).resolve()) if bedpostx else None,
    "staged_at": datetime.now(timezone.utc).isoformat(),
}
Path(output).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
    log "Imported official-layout HCP preprocessed DWI for $SUBJECT"
}

preprocessed_subject_ready() {
    local src="$1"
    local layout dwi t1 bedpostx name reuse
    layout="$(hcp_layout "$src")"
    if [[ "$layout" == neurosnake ]]; then
        dwi="$src/base/hcp_preprocessed"
        t1="$src/base/T1.nii.gz"
        bedpostx="$src/bedpostx_gpu"
    else
        dwi="$src/${HCP_PREPROCESSED_DWI_RELPATH:-T1w/Diffusion}"
        t1="$src/${HCP_PREPROCESSED_T1_RELPATH:-T1w/T1w_acpc_dc_restore.nii.gz}"
        bedpostx="$src/${HCP_BEDPOSTX_RELPATH:-T1w/Diffusion.bedpostX}"
    fi
    [[ -f "$t1" ]] || return 1
    for name in data.nii.gz bvals bvecs nodif_brain_mask.nii.gz; do
        [[ -f "$dwi/$name" ]] || return 1
    done
    reuse="$(hcp_reuse_bedpostx)"
    if to_bool "$reuse"; then
        for name in "${SAMPLE_FILES[@]}"; do
            [[ -f "$bedpostx/$name" ]] || return 1
        done
    fi
    return 0
}

case "${HCP_SOURCE_LAYOUT:-auto}" in
    auto|neurosnake|official) ;;
    *) die "HCP_SOURCE_LAYOUT must be auto, neurosnake or official" ;;
esac

if [[ "${1:-}" == "--ready" ]]; then
    if preprocessed_subject_ready "${2:?--ready needs SRC_DIR}"; then
        exit 0
    fi
    exit 1
fi

hcp_require_contract
if [[ "$(hcp_layout "$SRC")" == neurosnake ]]; then
    stage_neurosnake
else
    stage_official
fi
hook_seed_outputs

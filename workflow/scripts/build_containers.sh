#!/usr/bin/env bash
set -euo pipefail

# One entry point for building the NeuroSnake container images.
#
# The FSL-bearing images (fsl, mrtrix_with_fsl, neurosnake-core) keep their
# dedicated builder, because that script also runs the FSL/ptx2/MRtrix version
# policy and writes the version and SHA-256 manifests. Everything else is built
# here with the same atomic candidate/rename pattern, so a failed build never
# leaves a usable .sif behind.
#
# Profiles:
#   demo        neurosnake-core: FSL, MRtrix and ANTs in one image
#               (fast synthetic demo; no FreeSurfer image required)
#   demo-full   neurosnake-core plus freesurfer_fsl_ants (full 3-backend demo)
#   split       the per-tool images bash_python, ants, fsl, mrtrix_with_fsl,
#               mrtrix_with_ants (the alternative to neurosnake-core)
#   split-full  the per-tool images plus freesurfer_fsl_ants
#   all         every definition in profiles/definitions
#
# Usage:
#   bash workflow/scripts/build_containers.sh                 # demo profile
#   bash workflow/scripts/build_containers.sh --profile demo-full
#   bash workflow/scripts/build_containers.sh --profile split
#   bash workflow/scripts/build_containers.sh --profile all
#   bash workflow/scripts/build_containers.sh ants synthstrip # explicit stems
#
# Environment:
#   OUTPUT_DIR            image directory (default profiles/containers)
#   APPTAINER             runtime override (default: apptainer, else singularity)
#   CONTAINER_FAKEROOT    1 (default) adds --fakeroot; 0 lets SingularityCE
#                         select its unprivileged proot build path
#   REPLACE=1             rebuild over an existing image
#   FSL_VERSION           forwarded to the FSL builder (default 6.0.7.22)
#   FSL_IMAGE             image that holds /opt/fsl-<FSL_VERSION> (default: the
#                         NeuroDesk FSL 6.0.7.22 image, pinned by digest);
#                         required when FSL_VERSION is not 6.0.7.22
#   MRTRIX_VERSION        forwarded to the FSL builder (default 3.0.8)
#   ANTS_VERSION          build arg for the ANTs-bearing images (default 2.6.5)
#   FREESURFER_VERSION    build arg for the FreeSurfer images (default 8.1.0)
#   SYNTHSTRIP_VERSION    build arg for synthstrip (required, no default)

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(realpath "$script_dir/../..")"
definition_dir="$repo_root/profiles/definitions"
output_dir="${OUTPUT_DIR:-$repo_root/profiles/containers}"
runtime="${APPTAINER:-}"
replace="${REPLACE:-0}"
container_fakeroot="${CONTAINER_FAKEROOT:-1}"

ants_version="${ANTS_VERSION:-2.6.5}"
freesurfer_version="${FREESURFER_VERSION:-8.1.0}"
synthstrip_version="${SYNTHSTRIP_VERSION:-}"
fsl_version="${FSL_VERSION:-6.0.7.22}"
fsl_image="${FSL_IMAGE:-}"
default_fsl_image="docker.io/vnmd/fsl_6.0.7.22@sha256:7532b5a88e8fd830b1d60b89532bfeb6158e9b1035d79182d944e7966f4abfb5"

DEMO_STEMS=(neurosnake-core)
DEMO_FULL_STEMS=(neurosnake-core freesurfer_fsl_ants)
SPLIT_STEMS=(bash_python ants fsl mrtrix_with_fsl mrtrix_with_ants)
SPLIT_FULL_STEMS=(bash_python ants fsl mrtrix_with_fsl mrtrix_with_ants freesurfer_fsl_ants)
# Every stem here must have a matching profiles/definitions/<stem>.def.
# synthmorph is deliberately absent: it has no definition of its own, and
# freesurfer_fsl_ants provides mri_synthmorph.
ALL_STEMS=(
    neurosnake-core
    bash_python
    ants
    fsl
    mrtrix_with_fsl
    mrtrix_with_ants
    freesurfer
    freesurfer_fsl_ants
    synthstrip
)
# Delegated to build_fsl_containers.sh, which validates the version policy.
FSL_DELEGATED=(fsl mrtrix_with_fsl neurosnake-core)

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
to_bool() { case "${1:-0}" in 1|true|TRUE|yes|YES|y|Y) return 0 ;; *) return 1 ;; esac; }

# FSL comes from an image that holds /opt/fsl-<version> (see the definitions).
# The default is the NeuroDesk image of FSL 6.0.7.22, pinned by digest; another
# FSL_VERSION needs its own FSL_IMAGE.
if [[ -z "$fsl_image" ]]; then
    if [[ "$fsl_version" != 6.0.7.22 ]]; then
        die "FSL_VERSION=$fsl_version needs FSL_IMAGE, an image that holds /opt/fsl-$fsl_version (NeuroDesk publishes docker.io/vnmd/fsl_<version>; pin it by digest)"
    fi
    fsl_image="$default_fsl_image"
fi

declare -a privilege_args=()
if to_bool "$container_fakeroot"; then
    privilege_args+=(--fakeroot)
fi

usage() {
    # The header comment: from line 4 to the first line that is not a comment.
    awk 'NR < 4 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"
}

profile="demo"
declare -a requested=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile)
            [[ $# -ge 2 ]] || die "--profile requires a value"
            profile="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            die "unknown argument: $1"
            ;;
        *)
            requested+=("$1")
            shift
            ;;
    esac
done

declare -a stems=()
if [[ ${#requested[@]} -gt 0 ]]; then
    stems=("${requested[@]}")
else
    case "$profile" in
        demo) stems=("${DEMO_STEMS[@]}") ;;
        demo-full) stems=("${DEMO_FULL_STEMS[@]}") ;;
        split) stems=("${SPLIT_STEMS[@]}") ;;
        split-full) stems=("${SPLIT_FULL_STEMS[@]}") ;;
        all) stems=("${ALL_STEMS[@]}") ;;
        *) die "unknown profile: $profile (expected demo, demo-full, split, split-full or all)" ;;
    esac
fi

for stem in "${stems[@]}"; do
    [[ -s "$definition_dir/$stem.def" ]] || die "definition unavailable: $definition_dir/$stem.def"
    if [[ "$stem" == synthstrip && -z "$synthstrip_version" ]]; then
        die "SYNTHSTRIP_VERSION must name a published synthstrip tag (no default)"
    fi
done

if [[ -z "$runtime" ]]; then
    if command -v apptainer >/dev/null 2>&1; then
        runtime=apptainer
    elif command -v singularity >/dev/null 2>&1; then
        runtime=singularity
    else
        die "neither apptainer nor singularity is available on PATH"
    fi
fi
command -v "$runtime" >/dev/null 2>&1 || die "container runtime unavailable: $runtime"
if [[ -n "${APPTAINER_TMPDIR:-}" ]]; then
    mkdir -p "$APPTAINER_TMPDIR"
fi
mkdir -p "$output_dir"

contains() {
    local needle="$1"
    shift
    local item
    for item in "$@"; do
        [[ "$item" != "$needle" ]] || return 0
    done
    return 1
}

build_args_for() {
    local stem="$1"
    case "$stem" in
        ants) printf '%s\n' "--build-arg" "ANTS_VERSION=$ants_version" ;;
        mrtrix_with_ants)
            printf '%s\n' \
                "--build-arg" "ANTS_VERSION=$ants_version" \
                "--build-arg" "MRTRIX_VERSION=${MRTRIX_VERSION:-3.0.8}"
            ;;
        freesurfer)
            printf '%s\n' \
                "--build-arg" "FREESURFER_VERSION=$freesurfer_version" \
                "--build-arg" "FSL_VERSION=$fsl_version" \
                "--build-arg" "FSL_IMAGE=$fsl_image"
            ;;
        freesurfer_fsl_ants)
            printf '%s\n' \
                "--build-arg" "FREESURFER_VERSION=$freesurfer_version" \
                "--build-arg" "FSL_VERSION=$fsl_version" \
                "--build-arg" "FSL_IMAGE=$fsl_image" \
                "--build-arg" "ANTS_VERSION=$ants_version"
            ;;
        synthstrip)
            printf '%s\n' "--build-arg" "SYNTHSTRIP_VERSION=$synthstrip_version"
            ;;
        *) : ;;
    esac
}

build_direct() {
    local stem="$1"
    local definition="$definition_dir/$stem.def"
    local target="$output_dir/$stem.sif"
    local candidate="$output_dir/.${stem}.sif.building.$$"

    if [[ -e "$target" ]] && ! to_bool "$replace"; then
        printf 'Skipping %s: image exists (set REPLACE=1 to rebuild)\n' "$target"
        return 0
    fi

    declare -a args=()
    while IFS= read -r line; do
        [[ -z "$line" ]] || args+=("$line")
    done < <(build_args_for "$stem")

    printf 'Building %s from %s\n' "$target" "$definition"
    # shellcheck disable=SC2086
    if ! "$runtime" build "${privilege_args[@]}" \
        "${args[@]+"${args[@]}"}" "$candidate" "$definition"; then
        rm -f -- "$candidate"
        die "build failed: $stem"
    fi
    mv -f -- "$candidate" "$target"
    printf 'Installed image: %s\n' "$target"
}

declare -a delegated_fsl=()
for stem in "${stems[@]}"; do
    contains "$stem" "${FSL_DELEGATED[@]}" || continue
    if [[ -e "$output_dir/$stem.sif" ]] && ! to_bool "$replace"; then
        printf 'Skipping %s: image exists (set REPLACE=1 to rebuild)\n' "$output_dir/$stem.sif"
    else
        delegated_fsl+=("$stem")
    fi
done

if [[ ${#delegated_fsl[@]} -gt 0 ]]; then
    printf 'Delegating FSL-bearing images to build_fsl_containers.sh: %s\n' \
        "${delegated_fsl[*]}"
    OUTPUT_DIR="$output_dir" APPTAINER="$runtime" REPLACE="$replace" \
        CONTAINER_FAKEROOT="$container_fakeroot" \
        FSL_VERSION="$fsl_version" FSL_IMAGE="$fsl_image" \
        MRTRIX_VERSION="${MRTRIX_VERSION:-3.0.8}" \
        ANTS_VERSION="$ants_version" \
        bash "$script_dir/build_fsl_containers.sh" "${delegated_fsl[@]}"
fi

for stem in "${stems[@]}"; do
    if contains "$stem" "${FSL_DELEGATED[@]}"; then
        continue
    fi
    build_direct "$stem"
done

printf '\nContainer build complete. Images in: %s\n' "$output_dir"
printf 'Requested: %s\n' "${stems[*]}"

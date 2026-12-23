#!/usr/bin/env bash
set -euo pipefail

# Build the FSL-bearing images: fsl, mrtrix_with_fsl and neurosnake-core.
# Reusable definitions default to the pinned FSL 6.0.7.22, MRtrix 3.0.8 and
# ANTs 2.6.5; build arguments select another producer. With no arguments fsl and
# mrtrix_with_fsl are built. Pass stems to build only those images.
# FSL is copied from FSL_IMAGE (default: the NeuroDesk FSL 6.0.7.22 image,
# pinned by digest); another FSL_VERSION needs an FSL_IMAGE that holds
# /opt/fsl-<FSL_VERSION>.

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(realpath "$script_dir/../..")"
definition_dir="$repo_root/profiles/definitions"
output_dir="${OUTPUT_DIR:-$repo_root/profiles/containers}"
runtime="${APPTAINER:-}"
replace="${REPLACE:-0}"
container_fakeroot="${CONTAINER_FAKEROOT:-1}"
fsl_version="${FSL_VERSION:-6.0.7.22}"
fsl_image="${FSL_IMAGE:-}"
default_fsl_image="docker.io/vnmd/fsl_6.0.7.22@sha256:7532b5a88e8fd830b1d60b89532bfeb6158e9b1035d79182d944e7966f4abfb5"
mrtrix_version="${MRTRIX_VERSION:-3.0.8}"
ants_version="${ANTS_VERSION:-2.6.5}"
expected_fsl="${EXPECTED_FSL_VERSION:-}"
minimum_ptx2="${MINIMUM_PTX2_VERSION:-}"
expected_mrtrix="${EXPECTED_MRTRIX_COMMIT:-}"
validator="$script_dir/validate_fsl_container.py"

if [[ -z "$expected_fsl" ]]; then
    expected_fsl="$fsl_version"
fi
if [[ -z "$expected_mrtrix" && "$mrtrix_version" =~ ^[0-9a-fA-F]{40}$ ]]; then
    expected_mrtrix="$mrtrix_version"
fi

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

declare -a requested=("$@")
if [[ ${#requested[@]} -eq 0 ]]; then
    requested=(fsl mrtrix_with_fsl)
fi
for stem in "${requested[@]}"; do
    case "$stem" in
        fsl|mrtrix_with_fsl|neurosnake-core) ;;
        *) die "unsupported FSL-bearing image: $stem" ;;
    esac
done

declare -a privilege_args=()
if to_bool "$container_fakeroot"; then
    privilege_args+=(--fakeroot)
fi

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
[[ -f "$validator" ]] || die "validator unavailable: $validator"
if [[ -n "${APPTAINER_TMPDIR:-}" ]]; then
    mkdir -p "$APPTAINER_TMPDIR"
fi
mkdir -p "$output_dir"

declare -a candidates=()
declare -a targets=()
cleanup() {
    local path
    for path in "${candidates[@]}"; do
        [[ ! -e "$path" ]] || rm -f -- "$path"
    done
}
trap cleanup EXIT

build_one() {
    local stem="$1"
    shift
    local definition="$definition_dir/$stem.def"
    local target="$output_dir/$stem.sif"
    local candidate="$output_dir/.${stem}.sif.building.$$"

    [[ -s "$definition" ]] || die "definition unavailable: $definition"
    if [[ -e "$target" ]] && ! to_bool "$replace"; then
        die "$target exists; set REPLACE=1 only when deliberate replacement is intended"
    fi
    candidates+=("$candidate")
    targets+=("$target")
    printf 'Building %s from %s with %s\n' \
        "$candidate" "$definition" "$*"
    "$runtime" build "${privilege_args[@]}" "$@" "$candidate" "$definition"
}

for stem in "${requested[@]}"; do
    case "$stem" in
        fsl)
            build_one fsl \
                --build-arg "FSL_VERSION=$fsl_version" \
                --build-arg "FSL_IMAGE=$fsl_image"
            ;;
        mrtrix_with_fsl)
            build_one mrtrix_with_fsl \
                --build-arg "FSL_VERSION=$fsl_version" \
                --build-arg "FSL_IMAGE=$fsl_image" \
                --build-arg "MRTRIX_VERSION=$mrtrix_version"
            ;;
        neurosnake-core)
            build_one neurosnake-core \
                --build-arg "FSL_VERSION=$fsl_version" \
                --build-arg "FSL_IMAGE=$fsl_image" \
                --build-arg "MRTRIX_VERSION=$mrtrix_version" \
                --build-arg "ANTS_VERSION=$ants_version"
            ;;
    esac
done

declare -a policy_args=(--require-same-fsl)
if [[ -n "$expected_fsl" ]]; then
    policy_args+=(--expected-fsl "$expected_fsl")
fi
if [[ -n "$minimum_ptx2" ]]; then
    policy_args+=(--minimum-ptx2 "$minimum_ptx2")
fi
if [[ -n "$expected_mrtrix" ]]; then
    policy_args+=(--expected-mrtrix "$expected_mrtrix")
fi

python3 "$validator" \
    --runtime "$runtime" \
    "${policy_args[@]}" \
    "${candidates[@]}"

for index in "${!candidates[@]}"; do
    mv -f -- "${candidates[$index]}" "${targets[$index]}"
    printf 'Installed validated image: %s\n' "${targets[$index]}"
done

python3 "$validator" \
    --runtime "$runtime" \
    "${policy_args[@]}" \
    --output "$output_dir/fsl_container_versions.tsv" \
    "${targets[@]}"
{
    printf 'sha256\tcontainer\n'
    for target in "${targets[@]}"; do
        printf '%s\t%s\n' "$(sha256sum "$target" | awk '{print $1}')" "$target"
    done
} > "$output_dir/fsl_container_sha256.tsv"
printf 'FSL container build complete: requested FSL=%s (from %s) MRtrix=%s ANTs=%s' \
    "$fsl_version" "$fsl_image" "$mrtrix_version" "$ants_version"
if [[ -n "$minimum_ptx2" ]]; then
    printf ', fsl-ptx2 >= %s' "$minimum_ptx2"
fi
printf '\n'

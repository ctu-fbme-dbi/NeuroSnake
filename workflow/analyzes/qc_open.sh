#!/usr/bin/env bash
set -u

usage() {
  cat <<'EOF'
Usage: qc_open.sh <subject_output_dir> <method_id> [engine]

Resolve a NeuroSnake parcellation plus mean_b0 underlay and print or launch an
interactive QC command. In headless sessions, commands are printed and no GUI is
started.
EOF
}

if [[ $# -lt 2 || $# -gt 3 ]]; then
  usage >&2
  exit 2
fi

subject_dir="$1"
method_id="$2"
engine="${3:-mrtrix}"

if [[ ! -d "$subject_dir" ]]; then
  echo "[ERROR] subject_output_dir is not a directory: $subject_dir" >&2
  exit 1
fi

subject_dir="$(cd "$subject_dir" && pwd -P)"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
subject_id="$(basename "$subject_dir")"
hemi="${method_id%%_*}"
underlay="$subject_dir/masks/mean_b0.nii.gz"

if [[ ! -f "$underlay" ]]; then
  echo "[ERROR] underlay not found: $underlay" >&2
  exit 1
fi

case "$engine" in
  mrtrix)
    target_dir="$subject_dir/mrtrix_tract_st/$method_id"
    results_dir="${target_dir}_results"
    parc_mif="$results_dir/${hemi}_compartments_indexed_voxels.mif"
    exported_nii="$results_dir/nifti/${hemi}_compartments_indexed_voxels.nii.gz"
    ;;
  fsl)
    method_tail="${method_id#${hemi}_}"
    target_dir="$subject_dir/fsl_tract/tractography_st_${hemi}_thalamus_${method_tail}"
    results_dir="${target_dir}_results"
    parc_mif=""
    exported_nii="$results_dir/${hemi}_compartments_indexed_voxels.nii.gz"
    ;;
  *)
    echo "[ERROR] engine must be 'mrtrix' or 'fsl': $engine" >&2
    exit 2
    ;;
esac

qc_nii="$script_dir/results/qc/${subject_id}_${method_id}_parcellation.nii.gz"
parc_nii=""
if [[ -f "$qc_nii" ]]; then
  parc_nii="$qc_nii"
elif [[ -f "$exported_nii" ]]; then
  parc_nii="$exported_nii"
fi

if [[ -z "$parc_nii" && -d "$subject_dir" ]]; then
  found_nii="$(find "$subject_dir" -path "*${method_id}*" -name "*compartments_indexed_voxels.nii.gz" -print -quit 2>/dev/null || true)"
  if [[ -n "$found_nii" ]]; then
    parc_nii="$found_nii"
  fi
fi

if [[ -n "${parc_mif:-}" && ! -f "$parc_mif" ]]; then
  found_mif="$(find "$subject_dir" -path "*${method_id}*" -name "*compartments_indexed_voxels.mif" -print -quit 2>/dev/null || true)"
  parc_mif="$found_mif"
fi

label_file="$results_dir/${method_id}_itksnap_labels.txt"

write_labels() {
  mkdir -p "$(dirname "$label_file")"
  {
    if [[ -f "$results_dir/st_target_compartment_map.tsv" ]]; then
      awk -F '\t' '
        NR == 1 {
          for (i = 1; i <= NF; i++) {
            if ($i == "target_name") col = i
          }
          next
        }
        col && $col != "" { print $col }
      ' "$results_dir/st_target_compartment_map.tsv" | sort
    elif [[ "$engine" == "mrtrix" && -d "$target_dir" ]]; then
      for f in "$target_dir"/density_*_seeded.mif; do
        [[ -e "$f" ]] || continue
        b="$(basename "$f")"
        b="${b#density_}"
        b="${b%_seeded.mif}"
        b="${b#thalamus_}"
        printf '%s\n' "$b"
      done | sort
    elif [[ "$engine" == "fsl" && -d "$target_dir" ]]; then
      for f in "$target_dir"/seeds_to_*_thr.nii.gz; do
        [[ -e "$f" ]] || continue
        b="$(basename "$f")"
        b="${b#seeds_to_}"
        b="${b%%_from*}"
        printf '%s\n' "$b"
      done | sort
    fi
  } | awk '
    BEGIN { idx = 0 }
    NF {
      idx += 1
      r = (idx * 97) % 256
      g = (idx * 57 + 80) % 256
      b = (idx * 37 + 160) % 256
      printf "%d %d %d %d 1 1 0 \"%s\"\n", idx, r, g, b, $0
    }
  ' > "$label_file"
}

quote_cmd() {
  printf '%q ' "$@"
  printf '\n'
}

can_launch_gui() {
  [[ -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ]]
}

print_resolved_paths() {
  echo "Subject dir  : $subject_dir"
  echo "Engine       : $engine"
  echo "Method id    : $method_id"
  echo "Target dir   : $target_dir"
  echo "Results dir  : $results_dir"
  echo "Underlay     : $underlay"
  echo "Parc NIfTI   : ${parc_nii:-not found}"
  echo "Parc MIF     : ${parc_mif:-not found}"
  echo "Labels       : $label_file"
}

print_resolved_paths

if [[ -n "$parc_nii" ]]; then
  write_labels
  itksnap_cmd=(itksnap -g "$underlay" -s "$parc_nii" -l "$label_file")
  if command -v itksnap >/dev/null 2>&1 && can_launch_gui; then
    echo "Launching:"
    quote_cmd "${itksnap_cmd[@]}"
    nohup "${itksnap_cmd[@]}" >/dev/null 2>&1 &
    exit 0
  fi
  if ! command -v itksnap >/dev/null 2>&1; then
    echo "itksnap not found on PATH. Command:"
  else
    echo "Headless session detected. Command:"
  fi
  quote_cmd "${itksnap_cmd[@]}"
  exit 0
fi

if [[ -n "${parc_mif:-}" && -f "$parc_mif" ]]; then
  mrview_cmd=(mrview "$underlay" -overlay.load "$parc_mif")
  if command -v mrview >/dev/null 2>&1 && can_launch_gui; then
    echo "Launching:"
    quote_cmd "${mrview_cmd[@]}"
    nohup "${mrview_cmd[@]}" >/dev/null 2>&1 &
    exit 0
  fi
  if ! command -v mrview >/dev/null 2>&1; then
    echo "mrview not found on PATH. Command:"
  else
    echo "Headless session detected. Command:"
  fi
  quote_cmd "${mrview_cmd[@]}"
  exit 0
fi

echo "[ERROR] no parcellation NIfTI or MIF found for $method_id ($engine)" >&2
exit 1

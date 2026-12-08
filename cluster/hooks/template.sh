#!/usr/bin/env bash
# Hook contract, run once per subject in the job after the shared roots are staged:
# SRC subject folder on persistent storage (read only); DST empty subject folder in scratch; SUBJECT id.
# NEUROSNAKE_CONFIG scratch study YAML; NEUROSNAKE_CHECKOUT scratch repository; NEUROSNAKE_SCRATCH job scratch root.
# NEUROSNAKE_CONTAINER_RUNTIME apptainer or singularity; each submit.sh --hook-env KEY=VALUE arrives as variable KEY.
# Write only inside NEUROSNAKE_SCRATCH, never touch SRC, leave DST in the layout the input provider expects.
# On failure exit non-zero with one line on stderr. --ready SRC exits 0 when ready, 1 when not, and writes nothing.
set -euo pipefail

if [[ "${1:-}" == "--ready" ]]; then
    if [[ -d "${2:?--ready needs SRC_DIR}/base" ]]; then
        exit 0
    fi
    exit 1
fi

cp -aL "$SRC"/. "$DST"/

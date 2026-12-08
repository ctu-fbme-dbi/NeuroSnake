#!/usr/bin/env bash
# Compatibility entrypoint.  All configuration, preflight, planning, resume,
# execution, logging, and attempt-record behavior lives in the installed CLI.
set -Eeuo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(realpath "$script_dir/../..")"
export PYTHONPATH="$project_root/workflow/lib${PYTHONPATH:+:$PYTHONPATH}"

python_bin="${NEUROSNAKE_PYTHON:-python3}"
mode="run"
forward=()
for argument in "$@"; do
    case "$argument" in
        --dry-run|-n) mode="plan" ;;
        *) forward+=("$argument") ;;
    esac
done

exec "$python_bin" -m neurosnake "$mode" \
    --project-root "$project_root" "${forward[@]}"

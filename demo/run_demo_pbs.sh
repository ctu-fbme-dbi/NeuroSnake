#!/usr/bin/env bash
# PBS job for the NeuroSnake diagnostic demo. Runs the dry run, the execute, or both.
#
# Intended resources: 4 CPUs, 16 GB memory, 2 hours wall time (DEMO_PROFILE=fast).
# DEMO_PROFILE=full needs 20 CPUs (18 for tckgen, plus the site reserve); the wrapper
# refuses fewer. Set them at submission, because cluster resource syntax differs between sites:
#
#   qsub -l select=1:ncpus=4:mem=16gb -l walltime=02:00:00 \
#        -v NEUROSNAKE_CONDA_ENV=/path/to/env,CONTAINER_DIR=/path/to/sif \
#        demo/run_demo_pbs.sh
#
#   qsub -l select=1:ncpus=20:mem=<memory> -l walltime=<time> \
#        -v NEUROSNAKE_CONDA_ENV=/path/to/env,CONTAINER_DIR=/path/to/sif,DEMO_PROFILE=full,FS_LICENSE=/path/to/license.txt \
#        demo/run_demo_pbs.sh
#
# The memory and time of the full profile are not measured yet; see docs/demo.md.
#
# Required environment (fails clearly when missing):
#   NEUROSNAKE_CONDA_ENV  conda environment whose bin/ holds snakemake
#   CONTAINER_DIR         directory of the demo .sif images: neurosnake-core.sif (or the five
#                         per-tool images with CONTAINER_SET=split), plus
#                         freesurfer_fsl_ants.sif for DEMO_PROFILE=full
#   FS_LICENSE            path to FreeSurfer license.txt (required when DEMO_PROFILE=full and DEMO_MODE!=dryrun)
#
# Optional:
#   DEMO_MODE             dryrun, execute or both (default: both). Use dryrun in a
#                         short job first to check the plan, then execute in another.
#   RUN_DIR               run directory (default: demo/runs/pbs-<jobid>). Set it to a
#                         scratch path if the site keeps job output there.
#   DEMO_DIR, DEMO_PROFILE, CONTAINER_SET, CONTAINER_RUNTIME, SYNTHMORPH_SIF and FS_LICENSE
#                         are passed through to run_demo.sh.
#
# Submit from the repository root. A git checkout must be on a branch with no
# uncommitted tracked changes; the job refuses any other checkout before it plans.
# A tree without .git (an unpacked archive) runs too, and the run records its
# release version instead of a commit. Cluster-specific paths come from the
# environment, not from this script.

set -euo pipefail

[[ -n "${NEUROSNAKE_CONDA_ENV:-}" ]] \
    || { echo "ERROR: NEUROSNAKE_CONDA_ENV is not set (conda environment with snakemake)" >&2; exit 1; }
[[ -n "${CONTAINER_DIR:-}" ]] \
    || { echo "ERROR: CONTAINER_DIR is not set (directory of the demo .sif images)" >&2; exit 1; }

demo_mode="${DEMO_MODE:-both}"
case "$demo_mode" in
    dryrun|execute|both) ;;
    *) echo "ERROR: DEMO_MODE must be dryrun, execute or both, got '$demo_mode'" >&2; exit 1 ;;
esac

if [[ "${DEMO_PROFILE:-fast}" == full ]]; then
    [[ "${PBS_NCPUS:-}" =~ ^[0-9]+$ ]] && (( PBS_NCPUS >= 20 )) \
        || { echo "ERROR: DEMO_PROFILE=full needs at least 20 CPUs on a cluster; PBS_NCPUS is '${PBS_NCPUS:-unset}'" >&2; exit 1; }
    if [[ "$demo_mode" != dryrun ]]; then
        [[ -n "${FS_LICENSE:-}" ]] \
            || { echo "ERROR: DEMO_PROFILE=full requires FS_LICENSE for execute mode (export FS_LICENSE=/path/to/license.txt)" >&2; exit 1; }
        [[ -f "$FS_LICENSE" && -r "$FS_LICENSE" ]] \
            || { echo "ERROR: FS_LICENSE is not a readable file: $FS_LICENSE" >&2; exit 1; }
    fi
fi

cd "${PBS_O_WORKDIR:?PBS_O_WORKDIR is not set; run this script through qsub}"
[[ -f workflow/NeuroSnake.smk ]] \
    || { echo "ERROR: $PWD is not the repository root (no workflow/NeuroSnake.smk)" >&2; exit 1; }

if [[ -e .git ]]; then
    command -v git >/dev/null 2>&1 \
        || { echo "ERROR: git not found; this checkout needs git to read its state" >&2; exit 1; }
    git rev-parse --git-dir >/dev/null 2>&1 \
        || { echo "ERROR: $PWD has a .git entry that git cannot read; the traversal selector needs git state" >&2; exit 1; }
    git symbolic-ref --quiet --short HEAD >/dev/null 2>&1 \
        || { echo "ERROR: $PWD has a detached HEAD; check out a branch before submitting" >&2; exit 1; }
    if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
        git status --short --untracked-files=no | head -n 10 >&2
        echo "ERROR: $PWD has uncommitted tracked changes; commit or stash them before submitting" >&2
        exit 1
    fi
fi

export CORES="${PBS_NCPUS:-4}"
job_id="${PBS_JOBID:-manual}"
export RUN_DIR="${RUN_DIR:-demo/runs/pbs-${job_id%%.*}}"
export CONTAINER_DIR
export PATH="$NEUROSNAKE_CONDA_ENV/bin:$PATH"

echo "[pbs] job $job_id on $(hostname); mode $demo_mode; cores $CORES; run dir $RUN_DIR"
if [[ "$demo_mode" != execute ]]; then
    bash demo/run_demo.sh
fi
if [[ "$demo_mode" != dryrun ]]; then
    bash demo/run_demo.sh --execute
fi

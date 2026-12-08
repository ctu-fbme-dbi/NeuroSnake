#!/usr/bin/env bash
# Merge one completed scratch directory into persistent storage.

set -euo pipefail
umask 0007

backend="${COPY_BACK_BACKEND:-rsync}"
source_dir=""
destination_dir=""

usage() {
    cat <<'EOF'
Usage:
  sync_copyback.sh --source DIR --destination DIR [--backend rsync|cp]

The default rsync backend merges source contents into the destination without
deleting unrelated files. Transfers use a destination-side partial directory,
so a later job can resume an interrupted copy without exposing temporary data
as a completed output. Ownership is not preserved; new files inherit the
persistent destination's project group and are normalized to group rwX.

The cp backend is an explicit compatibility escape hatch. It is merge-safe but
not resumable.
EOF
}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

while (($#)); do
    case "$1" in
        --source) source_dir="${2:-}"; shift 2 ;;
        --destination) destination_dir="${2:-}"; shift 2 ;;
        --backend) backend="${2:-}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
done

[[ -d "$source_dir" ]] || die "source directory not found: $source_dir"
[[ -n "$destination_dir" && "$destination_dir" == /* \
    && "$destination_dir" != / ]] \
    || die "destination must be an absolute non-root path"
[[ "$backend" =~ ^(rsync|cp)$ ]] || die "backend must be rsync or cp"

mkdir -p "$destination_dir"
chmod g+rwx,o-rwx,g+s "$destination_dir"

case "$backend" in
    rsync)
        command -v rsync >/dev/null 2>&1 \
            || die "rsync is unavailable; install it or set COPY_BACK_BACKEND=cp"
        printf '[COPY_BACK_RSYNC] %s -> %s\n' "$source_dir" "$destination_dir"
        rsync \
            --archive \
            --no-owner \
            --no-group \
            --partial \
            --partial-dir=.neurosnake-rsync-partial \
            --chmod=ug+rwX,o-rwx,Dg+s \
            --human-readable \
            --info=progress2,stats2 \
            "$source_dir"/ "$destination_dir"/
        ;;
    cp)
        printf '[COPY_BACK_CP] %s -> %s\n' "$source_dir" "$destination_dir"
        cp -a "$source_dir"/. "$destination_dir"/
        chmod -R g+rwX,o-rwx "$destination_dir"
        find "$destination_dir" -type d -exec chmod g+s {} +
        ;;
esac

#!/usr/bin/env bash

set -euo pipefail

MODULE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
tmp="$(mktemp -d)"
cleanup() {
    chmod -R u+rwX "$tmp" 2>/dev/null || true
    rm -rf "$tmp"
}
trap cleanup EXIT

remote_run="$tmp/remote/original_run_name"
local_root="$tmp/local"
fake_bin="$tmp/bin"
mkdir -p \
    "$remote_run/logs" \
    "$remote_run/output/S01/results" \
    "$remote_run/output/S01/.snakemake" \
    "$remote_run/output/S02/results" \
    "$fake_bin"

printf 'config\n' > "$remote_run/config.effective.job.yaml"
printf 'log\n' > "$remote_run/logs/job.log"
printf 'keep\n' > "$remote_run/output/S01/results/map.nii.gz"
printf 'exclude\n' > "$remote_run/output/S01/.snakemake/state"
printf 'other subject\n' > "$remote_run/output/S02/results/map.nii.gz"

manifest="$tmp/test.patterns"
printf '%s\n' \
    'config.effective.*.yaml' \
    'logs/**' \
    'output/*/results/**' \
    '!**/.snakemake/**' > "$manifest"

# The fake ssh executes the requested inventory command on the local fixture.
cat > "$fake_bin/ssh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
while [[ "${1:-}" == "-p" || "${1:-}" == "-i" ]]; do shift 2; done
shift # remote host
bash -c "$1"
EOF

# The fake scp copies one remote-style source path into the requested file.
cat > "$fake_bin/scp" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
while [[ "${1:-}" == "-p" ]]; do shift; done
while [[ "${1:-}" == "-P" || "${1:-}" == "-i" ]]; do shift 2; done
source="${1#*:}"
destination="$2"
cp -p -- "$source" "$destination"
EOF
chmod +x "$fake_bin/ssh" "$fake_bin/scp"

PATH="$fake_bin:$PATH" "$MODULE_DIR/pull_selected_outputs.sh" \
    --remote fake.example \
    --remote-run "$remote_run" \
    --local-root "$local_root" \
    --manifest "$manifest" \
    --subjects S01 \
    --backend scp > "$tmp/selected.txt"

destination="$local_root/original_run_name"
test -f "$destination/config.effective.job.yaml"
test -f "$destination/logs/job.log"
test -f "$destination/output/S01/results/map.nii.gz"
test ! -e "$destination/output/S02/results/map.nii.gz"
test ! -e "$destination/output/S01/.snakemake/state"
test -f "$destination/selected_files.sha256.tsv"
grep -q $'^output/S01/results/map.nii.gz\t' "$destination/selected_files.sha256.tsv"
grep -q "fake.example:$remote_run/output/S01/results/map.nii.gz" \
    "$destination/selected_files.sha256.tsv"

mkdir -p "$remote_run/output/S02/results"
printf 'second subject\n' > "$remote_run/output/S02/results/map.nii.gz"
PATH="$fake_bin:$PATH" "$MODULE_DIR/pull_selected_outputs.sh" \
    --remote fake.example \
    --remote-run "$remote_run" \
    --local-root "$local_root" \
    --manifest "$manifest" \
    --subjects S02 \
    --backend scp >"$tmp/second-subject-selected.txt"

grep -q $'^output/S01/results/map.nii.gz\t' "$destination/selected_files.sha256.tsv"
grep -q $'^output/S02/results/map.nii.gz\t' "$destination/selected_files.sha256.tsv"
test "$(awk -F '\t' '$1 == "output/S01/results/map.nii.gz" {n++} END {print n+0}' \
    "$destination/selected_files.sha256.tsv")" -eq 1

alias_remote="$tmp/remote/manual_copy_run"
mkdir -p \
    "$alias_remote/output/S01/target_parcellation/Copy of fsl/left_ants_competitive" \
    "$alias_remote/output/S01/target_parcellation/Copy of mrtrix/left_ants_competitive" \
    "$alias_remote/output/S01/target_parcellation/fsl/unreadable_old" \
    "$alias_remote/output/S01/target_parcellation/mrtrix/unreadable_old"
printf 'fsl artifact\n' > \
    "$alias_remote/output/S01/target_parcellation/Copy of fsl/left_ants_competitive/.complete"
printf 'mrtrix artifact\n' > \
    "$alias_remote/output/S01/target_parcellation/Copy of mrtrix/left_ants_competitive/.complete"
printf 'must never be inventoried\n' > \
    "$alias_remote/output/S01/target_parcellation/fsl/unreadable_old/result.nii.gz"
printf 'must never be inventoried\n' > \
    "$alias_remote/output/S01/target_parcellation/mrtrix/unreadable_old/result.nii.gz"
chmod 000 \
    "$alias_remote/output/S01/target_parcellation/fsl" \
    "$alias_remote/output/S01/target_parcellation/mrtrix"
alias_manifest="$tmp/alias.patterns"
printf '%s\n' 'output/*/target_parcellation/**' >"$alias_manifest"

PATH="$fake_bin:$PATH" "$MODULE_DIR/pull_selected_outputs.sh" \
    --remote fake.example \
    --remote-run "$alias_remote" \
    --local-root "$local_root" \
    --manifest "$alias_manifest" \
    --subjects S01 \
    --backend scp \
    --normalize-copy-of-target-engines >"$tmp/alias-selected.txt"

alias_destination="$local_root/manual_copy_run"
test -f "$alias_destination/output/S01/target_parcellation/fsl/left_ants_competitive/.complete"
test -f "$alias_destination/output/S01/target_parcellation/mrtrix/left_ants_competitive/.complete"
test ! -e "$alias_destination/output/S01/target_parcellation/Copy of fsl"
test ! -e "$alias_destination/output/S01/target_parcellation/Copy of mrtrix"
test ! -e "$alias_destination/output/S01/target_parcellation/fsl/unreadable_old"
test ! -e "$alias_destination/output/S01/target_parcellation/mrtrix/unreadable_old"
grep -q $'^output/S01/target_parcellation/fsl/left_ants_competitive/.complete\t' \
    "$alias_destination/selected_files.sha256.tsv"
grep -Fq \
    "fake.example:$alias_remote/output/S01/target_parcellation/Copy of fsl/left_ants_competitive/.complete" \
    "$alias_destination/selected_files.sha256.tsv"

printf 'OK: selective scp transfer preserves structure and normalizes explicit aliases\n'

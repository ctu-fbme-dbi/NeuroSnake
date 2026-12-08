#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
helper="$(realpath "$script_dir/../sync_copyback.sh")"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT

source_dir="$tmp/source"
destination="$tmp/destination"
mkdir -p "$source_dir/nested" "$destination/other-subject"
printf 'first version\n' > "$source_dir/nested/result.nii.gz"
printf '#!/usr/bin/env bash\n' > "$source_dir/nested/replay.sh"
chmod 0755 "$source_dir/nested/replay.sh"
printf 'must survive\n' > "$destination/other-subject/existing.txt"

bash "$helper" \
    --backend rsync \
    --source "$source_dir" \
    --destination "$destination" > "$tmp/first.log"

test -f "$destination/nested/result.nii.gz"
test -x "$destination/nested/replay.sh"
test -f "$destination/other-subject/existing.txt"
test ! -e "$destination/.neurosnake-rsync-partial"
test "$(stat -c '%a' "$destination/nested/result.nii.gz")" = 660
test "$(stat -c '%a' "$destination/nested/replay.sh")" = 770
test "$(stat -c '%a' "$destination/nested")" = 2770

printf 'second version\n' > "$source_dir/nested/result.nii.gz"
printf 'new output\n' > "$source_dir/new-result.txt"
bash "$helper" \
    --backend rsync \
    --source "$source_dir" \
    --destination "$destination" > "$tmp/resume.log"

grep -Fxq 'second version' "$destination/nested/result.nii.gz"
test -f "$destination/new-result.txt"
test -f "$destination/other-subject/existing.txt"
grep -Fq '[COPY_BACK_RSYNC]' "$tmp/resume.log"

cp_source="$tmp/cp-source"
cp_destination="$tmp/cp-destination"
mkdir -p "$cp_source"
printf 'compatibility\n' > "$cp_source/value.txt"
bash "$helper" \
    --backend cp \
    --source "$cp_source" \
    --destination "$cp_destination" > "$tmp/cp.log"
test -f "$cp_destination/value.txt"
test "$(stat -c '%a' "$cp_destination/value.txt")" = 660
grep -Fq '[COPY_BACK_CP]' "$tmp/cp.log"

if grep -q -- '--delete' "$helper"; then
    echo 'copy-back helper must never delete other batch outputs' >&2
    exit 1
fi

printf 'Resumable rsync copy-back checks passed.\n'

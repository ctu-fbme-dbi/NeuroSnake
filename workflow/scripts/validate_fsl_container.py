#!/usr/bin/env python3
"""Inspect FSL/ProbtrackX producers and optionally enforce a study policy."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


PROBE = r"""
set -eu
fsldir="${FSLDIR:-/opt/fsl}"
version_file="$fsldir/etc/fslversion"
test -s "$version_file"
ptx2_version="$(python3 -c '
import glob
import json
import os
import sys

records = []
for path in glob.glob(os.path.join(sys.argv[1], "fsl-ptx2-*.json")):
    with open(path, encoding="utf-8") as handle:
        record = json.load(handle)
    if record.get("name") == "fsl-ptx2":
        records.append(record)
if len(records) != 1:
    raise SystemExit(f"expected one fsl-ptx2 package record, found {len(records)}")
print(records[0]["version"])
' "$fsldir/conda-meta")"
binary="$(command -v probtrackx2_gpu)"
mrtrix_version=""
if [ -s /opt/neurosnake/mrtrix-resolved-version ]; then
    mrtrix_version="$(tr -d '[:space:]' < /opt/neurosnake/mrtrix-resolved-version)"
elif command -v git >/dev/null 2>&1 && [ -d /opt/mrtrix3/.git ]; then
    # Apptainer runs as the caller while image files commonly retain their
    # build-time owner.  Git 2.35.2+ therefore rejects this read-only checkout
    # as "dubious ownership".  A command-local safe.directory exception reads
    # the commit embedded in the SIF without mutating ~/.gitconfig or requiring
    # any host-side /opt/mrtrix3 directory.
    mrtrix_version="$(
        git -c safe.directory=/opt/mrtrix3 \
            -C /opt/mrtrix3 rev-parse HEAD 2>/dev/null || true
    )"
fi
printf 'fsl_version\t%s\n' "$(tr -d '[:space:]' < "$version_file")"
printf 'ptx2_version\t%s\n' "$ptx2_version"
printf 'probtrackx2_gpu\t%s\n' "$binary"
printf 'mrtrix_version\t%s\n' "$mrtrix_version"
""".strip()


class ValidationError(RuntimeError):
    """Raised when an image does not satisfy the frozen producer policy."""


def version_key(value: str) -> tuple[int, ...]:
    """Return a numeric comparison key for FSL's date-like package versions."""

    parts = tuple(int(part) for part in re.findall(r"\d+", value))
    if not parts:
        raise ValidationError(f"version has no numeric components: {value!r}")
    return parts


def probe_image(runtime: str, image: Path) -> dict[str, str]:
    if not image.is_file() or image.stat().st_size == 0:
        raise ValidationError(f"container is absent or empty: {image}")

    command = [runtime, "exec", "--cleanenv", str(image), "sh", "-c", PROBE]
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise ValidationError(f"container runtime is unavailable: {runtime}") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "no diagnostic output").strip()
        raise ValidationError(f"could not inspect {image}: {detail}") from exc

    fields: dict[str, str] = {}
    for line in completed.stdout.splitlines():
        key, separator, value = line.partition("\t")
        if separator and key in {
            "fsl_version",
            "ptx2_version",
            "probtrackx2_gpu",
            "mrtrix_version",
        }:
            fields[key] = value.strip()
    missing = sorted({"fsl_version", "ptx2_version", "probtrackx2_gpu"} - fields.keys())
    if missing:
        raise ValidationError(
            f"inspection output for {image} lacks field(s): {', '.join(missing)}"
        )
    fields.setdefault("mrtrix_version", "")
    return fields


def validate_image(
    runtime: str,
    image: Path,
    expected_fsl: str | None,
    minimum_ptx2: str | None,
    expected_mrtrix: str | None,
) -> dict[str, str]:
    fields = probe_image(runtime, image)
    if expected_fsl is not None and fields["fsl_version"] != expected_fsl:
        raise ValidationError(
            f"{image}: expected FSL {expected_fsl}, found {fields['fsl_version']}"
        )
    if minimum_ptx2 is not None and version_key(fields["ptx2_version"]) < version_key(
        minimum_ptx2
    ):
        raise ValidationError(
            f"{image}: fsl-ptx2 {fields['ptx2_version']} is older than "
            f"required {minimum_ptx2}"
        )
    if not fields["probtrackx2_gpu"].startswith("/"):
        raise ValidationError(
            f"{image}: probtrackx2_gpu did not resolve to an absolute path"
        )
    if (
        expected_mrtrix is not None
        and fields["mrtrix_version"]
        and fields["mrtrix_version"] != expected_mrtrix
    ):
        raise ValidationError(
            f"{image}: expected MRtrix commit {expected_mrtrix}, found "
            f"{fields['mrtrix_version']}"
        )
    return fields


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect resolved FSL/ProbtrackX versions in containers and optionally "
            "enforce an exact study release or minimum package policy."
        )
    )
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument(
        "--runtime",
        default=os.environ.get(
            "CONTAINER_RUNTIME", os.environ.get("APPTAINER", "apptainer")
        ),
    )
    parser.add_argument(
        "--expected-fsl",
        help="optional exact FSL release policy (for example, a frozen study)",
    )
    parser.add_argument(
        "--minimum-ptx2",
        help="optional minimum fsl-ptx2 package policy",
    )
    parser.add_argument(
        "--require-same-fsl",
        action="store_true",
        help="require every inspected image to contain the same resolved FSL release",
    )
    parser.add_argument(
        "--expected-mrtrix",
        help="optional exact MRtrix Git commit required in an MRtrix-bearing image",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="also write the successful tab-separated validation record here",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    records: list[tuple[Path, dict[str, str]]] = []
    errors: list[str] = []
    for image in args.images:
        resolved = image.resolve()
        try:
            fields = validate_image(
                args.runtime,
                resolved,
                args.expected_fsl,
                args.minimum_ptx2,
                args.expected_mrtrix,
            )
        except ValidationError as exc:
            errors.append(str(exc))
        else:
            records.append((resolved, fields))

    if errors:
        for error in errors:
            print(f"[FSL_CONTAINER_VERSION] {error}", file=sys.stderr)
        return 1

    if args.require_same_fsl:
        resolved_versions = sorted(
            {fields["fsl_version"] for _image, fields in records}
        )
        if len(resolved_versions) != 1:
            print(
                "[FSL_CONTAINER_VERSION] images resolve to different FSL releases: "
                + ", ".join(resolved_versions),
                file=sys.stderr,
            )
            return 1

    if args.expected_mrtrix and not any(
        fields["mrtrix_version"] for _image, fields in records
    ):
        print(
            "[FSL_CONTAINER_VERSION] no inspected image reports an MRtrix commit",
            file=sys.stderr,
        )
        return 1

    lines = [
        "container\tfsl_version\tptx2_version\tprobtrackx2_gpu\t"
        "mrtrix_version\tstatus"
    ]
    for image, fields in records:
        lines.append(
            "\t".join(
                (
                    str(image),
                    fields["fsl_version"],
                    fields["ptx2_version"],
                    fields["probtrackx2_gpu"],
                    fields["mrtrix_version"],
                    "accepted",
                )
            )
        )
    report = "\n".join(lines) + "\n"
    sys.stdout.write(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

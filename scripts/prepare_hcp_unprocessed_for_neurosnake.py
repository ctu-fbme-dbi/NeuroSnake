#!/usr/bin/env python3
"""
Prepare an HCP/HCA subject download for NeuroSnake's custom input layout.

The script scans a subject directory, selects T1 and one DWI reversed phase pair,
and writes:

    <output-root>/<subject>/base/T1.nii.gz
    <output-root>/<subject>/base/T1.json
    <output-root>/<subject>/base/AP.nii.gz
    <output-root>/<subject>/base/AP.json
    <output-root>/<subject>/base/AP.bvec
    <output-root>/<subject>/base/AP.bval
    <output-root>/<subject>/base/PA.nii.gz
    <output-root>/<subject>/base/PA.json
    <output-root>/<subject>/base/PA.bvec
    <output-root>/<subject>/base/PA.bval

For LR/RL data, the DWI files are written as LR.* and RL.* instead.

By default it creates symlinks, which is usually best for large NIfTI files.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "Data" / "neurosnake_input"

GRADIENT_SUFFIXES = {
    "bvec": (".bvec", ".bvecs"),
    "bval": (".bval", ".bvals"),
}

REQUIRED_OUTPUTS = (
    "T1.nii.gz",
    "T1.json",
)

PHASE_PAIRS = {
    "AP_PA": ("AP", "PA"),
    "LR_RL": ("LR", "RL"),
}

PHASE_PAIR_CHOICES = ("auto", "AP_PA", "LR_RL")


@dataclass(frozen=True)
class Candidate:
    path: Path
    score: int
    reason: str


def is_nifti_gz(path: Path) -> bool:
    return path.name.lower().endswith(".nii.gz")


def strip_known_suffix(path: Path) -> str:
    name = path.name
    low = name.lower()
    for suffix in (".nii.gz", ".bvecs", ".bvals", ".bvec", ".bval", ".json"):
        if low.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def has_phase_token(path: Path, phase: str) -> bool:
    phase = phase.lower()
    name = path.name.lower()
    tokens = (
        f"_{phase}.",
        f"_{phase}_",
        f"-{phase}.",
        f"-{phase}_",
        f"dir{phase}",
        f"dir-{phase}",
        f"pe{phase}",
    )
    return any(token in name for token in tokens)


def collect_files(root: Path, extra_roots: list[Path]) -> list[Path]:
    roots = [root] + extra_roots
    files: list[Path] = []
    for scan_root in roots:
        if not scan_root.exists():
            raise FileNotFoundError(f"Search path does not exist: {scan_root}")
        files.extend(path for path in scan_root.rglob("*") if path.is_file())
    return sorted(set(files))


def absolute_path(path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        return path
    return Path.cwd() / path


def score_t1(path: Path, preference: str) -> Candidate | None:
    if not is_nifti_gz(path):
        return None

    lower_path = str(path).lower()
    name = path.name.lower()
    if "t1" not in lower_path:
        return None
    if any(bad in lower_path for bad in ("diffusion", "dmri", "bedpostx")):
        return None

    score = 0
    reasons: list[str] = []
    if "unprocessed" in lower_path or "unprocstruc" in lower_path:
        score += 30
        reasons.append("unprocessed structural")
    if "t1w" in name:
        score += 40
        reasons.append("T1w")
    if "mpr" in name:
        score += 20
        reasons.append("MPR")
    if "other_files" in lower_path:
        score += 5
    if "setter" in name:
        score -= 80
        reasons.append("setter penalty")
    if "norm" in name:
        score -= 15
        reasons.append("norm penalty")

    if preference == "rms" and "rms" in name:
        score += 35
        reasons.append("preferred RMS")
    elif preference == "e1" and "_e1" in name:
        score += 35
        reasons.append("preferred e1")
    elif preference == "norm_rms" and "norm" in name and "rms" in name:
        score += 35
        reasons.append("preferred norm RMS")

    if "_e1" in name:
        score += 10
        reasons.append("echo e1")
    if "rms" in name:
        score += 12
        reasons.append("RMS")

    return Candidate(path, score, ", ".join(reasons))


def score_dwi(path: Path, phase: str) -> Candidate | None:
    if not is_nifti_gz(path):
        return None

    lower_path = str(path).lower()
    name = path.name.lower()
    if not any(token in lower_path for token in ("dmri", "dwi", "diffusion")):
        return None
    if not has_phase_token(path, phase):
        return None
    if any(bad in lower_path for bad in ("bedpostx", "qc/", "eddylogs")):
        return None

    score = 0
    reasons: list[str] = []
    if "unprocessed" in lower_path or "unprocdmri" in lower_path:
        score += 40
        reasons.append("unprocessed dMRI")
    if "other_files" in lower_path:
        score -= 35
        reasons.append("OTHER_FILES penalty")
    if "spinechofieldmap" in name or "fieldmap" in name:
        score -= 60
        reasons.append("fieldmap penalty")
    if "dmri" in name or "dwi" in name:
        score += 35
        reasons.append("DWI name")
    if has_phase_token(path, phase):
        score += 45
        reasons.append(f"{phase} phase token")
    if "dir" in name:
        score += 10
        reasons.append("dir run")

    return Candidate(path, score, ", ".join(reasons))


def score_phase_json(path: Path, phase: str) -> Candidate | None:
    if path.suffix.lower() != ".json" or not has_phase_token(path, phase):
        return None

    lower_path = str(path).lower()
    name = path.name.lower()
    score = 0
    reasons: list[str] = []
    if "diffusion" in lower_path:
        score += 30
        reasons.append("diffusion folder")
    if "unprocessed" in lower_path:
        score += 25
        reasons.append("unprocessed")
    if "dmri" in name or "dwi" in name:
        score += 40
        reasons.append("DWI json")
    if "spinechofieldmap" in name or "fieldmap" in name:
        score += 8
        reasons.append("phase-matched fieldmap fallback")
    return Candidate(path, score, ", ".join(reasons))


def output_names_for_phase_pair(phase_pair: tuple[str, str]) -> tuple[str, ...]:
    names = list(REQUIRED_OUTPUTS)
    for phase in phase_pair:
        names.extend(
            [
                f"{phase}.nii.gz",
                f"{phase}.json",
                f"{phase}.bvec",
                f"{phase}.bval",
            ]
        )
    return tuple(names)


def best(candidates: list[Candidate], label: str, warnings: list[str]) -> Candidate | None:
    candidates = [candidate for candidate in candidates if candidate.score > 0]
    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item.score, str(item.path)))
    if len(candidates) > 1 and candidates[0].score == candidates[1].score:
        warnings.append(
            f"{label}: multiple top-scoring candidates; selected {candidates[0].path}"
        )
    return candidates[0]


def find_same_stem_sidecar(nii: Path, files: list[Path], suffixes: tuple[str, ...]) -> Path | None:
    base = strip_known_suffix(nii)
    by_parent = []
    elsewhere = []
    for path in files:
        if strip_known_suffix(path) != base:
            continue
        if not path.name.lower().endswith(suffixes):
            continue
        if path.parent == nii.parent:
            by_parent.append(path)
        else:
            elsewhere.append(path)
    matches = sorted(by_parent or elsewhere)
    return matches[0] if matches else None


def phase_pair_has_dwi(files: list[Path], phase_pair: tuple[str, str], warnings: list[str]) -> bool:
    for phase in phase_pair:
        if best([c for p in files if (c := score_dwi(p, phase))], f"{phase}.nii.gz", warnings) is None:
            return False
    return True


def choose_phase_pair(files: list[Path], requested: str, warnings: list[str]) -> tuple[str, str]:
    if requested != "auto":
        return PHASE_PAIRS[requested]
    for key in ("AP_PA", "LR_RL"):
        phase_pair = PHASE_PAIRS[key]
        if phase_pair_has_dwi(files, phase_pair, warnings):
            return phase_pair
    warnings.append("No complete AP/PA or LR/RL DWI pair detected; defaulting missing report to AP/PA.")
    return PHASE_PAIRS["AP_PA"]


def select_sources(
    source: Path,
    extra_roots: list[Path],
    requested_phase_pair: str,
    t1_preference: str,
    allow_fieldmap_json: bool,
    warnings: list[str],
) -> tuple[tuple[str, str], dict[str, Path | None]]:
    files = collect_files(source, extra_roots)
    phase_pair = choose_phase_pair(files, requested_phase_pair, warnings)
    required_outputs = output_names_for_phase_pair(phase_pair)
    mapping: dict[str, Path | None] = {name: None for name in required_outputs}

    t1 = best([c for p in files if (c := score_t1(p, t1_preference))], "T1.nii.gz", warnings)
    if t1:
        mapping["T1.nii.gz"] = t1.path
        mapping["T1.json"] = find_same_stem_sidecar(t1.path, files, (".json",))

    for phase in phase_pair:
        dwi = best([c for p in files if (c := score_dwi(p, phase))], f"{phase}.nii.gz", warnings)
        if dwi:
            mapping[f"{phase}.nii.gz"] = dwi.path
            mapping[f"{phase}.json"] = find_same_stem_sidecar(dwi.path, files, (".json",))
            for kind, suffixes in GRADIENT_SUFFIXES.items():
                mapping[f"{phase}.{kind}"] = find_same_stem_sidecar(dwi.path, files, suffixes)

        if allow_fieldmap_json and mapping[f"{phase}.json"] is None:
            phase_json = best(
                [c for p in files if (c := score_phase_json(p, phase))],
                f"{phase}.json",
                warnings,
            )
            if phase_json:
                mapping[f"{phase}.json"] = phase_json.path
                warnings.append(
                    f"{phase}.json: no exact DWI sidecar found; using phase-matched JSON {phase_json.path}"
                )

    return phase_pair, mapping


def create_output(src: Path, dst: Path, method: str, force: bool, dry_run: bool) -> str:
    if dry_run:
        return "would create"

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and Path(os.readlink(dst)) == src:
            return "already linked"
        if not force:
            raise FileExistsError(f"Output exists, use --force to replace: {dst}")
        dst.unlink()

    if method == "symlink":
        dst.symlink_to(src)
    elif method == "hardlink":
        os.link(src, dst)
    elif method == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unknown method: {method}")
    return method


def write_manifest(base_dir: Path, rows: list[tuple[str, Path, Path, str]], dry_run: bool) -> None:
    if dry_run:
        return
    manifest = base_dir / "neurosnake_input_manifest.tsv"
    with manifest.open("w", encoding="utf-8") as handle:
        handle.write("output\tsource\taction\n")
        for name, src, _dst, action in rows:
            handle.write(f"{name}\t{src}\t{action}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create NeuroSnake custom input files from an HCP/HCA subject download."
    )
    parser.add_argument("source", type=Path, help="Downloaded HCP/HCA subject directory to scan.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Directory that will contain <subject>/base (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--subject",
        default=None,
        help="Output subject directory name. Defaults to the source directory name.",
    )
    parser.add_argument(
        "--extra-search-root",
        action="append",
        type=Path,
        default=[],
        help="Additional directory to scan for sidecars or gradients. Can be repeated.",
    )
    parser.add_argument(
        "--method",
        choices=("symlink", "hardlink", "copy"),
        default="symlink",
        help="How to create output files (default: symlink).",
    )
    parser.add_argument(
        "--t1-preference",
        choices=("rms", "e1", "norm_rms"),
        default="rms",
        help="Which multi-echo T1 variant to prefer when several exist (default: rms).",
    )
    parser.add_argument(
        "--phase-pair",
        choices=PHASE_PAIR_CHOICES,
        default="auto",
        help="DWI reversed phase pair to prepare. auto prefers AP/PA, then LR/RL (default: auto).",
    )
    parser.add_argument(
        "--allow-missing-gradients",
        action="store_true",
        help="Allow selected DWI .bvec/.bval files to be missing and create the remaining files.",
    )
    parser.add_argument(
        "--allow-missing-json",
        action="store_true",
        help="Allow selected DWI/T1 JSON files to be missing and create the remaining files.",
    )
    parser.add_argument(
        "--no-fieldmap-json-fallback",
        action="store_true",
        help="Do not use phase-matched SpinEchoFieldMap JSON files when DWI JSON sidecars are absent.",
    )
    parser.add_argument("--force", action="store_true", help="Replace existing output files.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned outputs without writing.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = absolute_path(args.source)
    output_root = absolute_path(args.output_root)
    subject = args.subject or args.source.name
    base_dir = output_root / subject / "base"

    warnings: list[str] = []
    try:
        phase_pair, mapping = select_sources(
            source=source,
            extra_roots=[absolute_path(p) for p in args.extra_search_root],
            requested_phase_pair=args.phase_pair,
            t1_preference=args.t1_preference,
            allow_fieldmap_json=not args.no_fieldmap_json_fallback,
            warnings=warnings,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    missing = [name for name, src in mapping.items() if src is None]
    allowed_missing = set()
    if args.allow_missing_gradients:
        for phase in phase_pair:
            allowed_missing.update({f"{phase}.bvec", f"{phase}.bval"})
    if args.allow_missing_json:
        allowed_missing.add("T1.json")
        for phase in phase_pair:
            allowed_missing.add(f"{phase}.json")
    hard_missing = [name for name in missing if name not in allowed_missing]

    print(f"Subject: {subject}")
    print(f"DWI phase pair: {'/'.join(phase_pair)}")
    print(f"Output base: {base_dir}")
    print("")
    print("Selected files:")
    for name in output_names_for_phase_pair(phase_pair):
        src = mapping[name]
        status = src if src is not None else "MISSING"
        print(f"  {name:<10} <- {status}")

    if warnings:
        print("")
        print("Warnings:")
        for warning in warnings:
            print(f"  - {warning}")

    if hard_missing:
        print("")
        print("ERROR: required files were not found:")
        for name in hard_missing:
            print(f"  - {name}")
        print("")
        print("Tip: add --extra-search-root if gradients/sidecars live in another HCP package.")
        return 1

    rows: list[tuple[str, Path, Path, str]] = []
    try:
        for name, src in mapping.items():
            if src is None:
                continue
            dst = base_dir / name
            action = create_output(src, dst, args.method, args.force, args.dry_run)
            rows.append((name, src, dst, action))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    write_manifest(base_dir, rows, args.dry_run)

    print("")
    if args.dry_run:
        print("Dry run complete; no files were written.")
    else:
        print(f"Created NeuroSnake input layout in {base_dir}")
        print(f"Manifest: {base_dir / 'neurosnake_input_manifest.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

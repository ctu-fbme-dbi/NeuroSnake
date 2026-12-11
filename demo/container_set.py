#!/usr/bin/env python3
"""Map each demo image role to its file in the core or the per-tool image set.

Roles are the names the demo records in containers.json. The core set runs the
five FSL, MRtrix and ANTs roles from neurosnake-core.sif; the split set uses one
per-tool image per role. Both sets use freesurfer_fsl_ants.sif for the full
profile.

    python demo/container_set.py --container-dir DIR --set core --profile fast
    python demo/container_set.py --container-dir DIR --set split --profile full --placeholders
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROLES: tuple[str, ...] = ("fsl", "ants", "bash_python", "mrtrix_with_fsl", "mrtrix_with_ants")
FULL_ROLES: tuple[str, ...] = (*ROLES, "freesurfer_fsl_ants")
SETS: tuple[str, ...] = ("core", "split")
PROFILES: tuple[str, ...] = ("fast", "full")
CORE_IMAGE = "neurosnake-core.sif"


def role_images(container_dir: Path, container_set: str, profile: str) -> dict[str, Path]:
    """Return role -> image path for one image set and demo profile."""
    if container_set not in SETS:
        raise ValueError(f"image set must be one of {', '.join(SETS)}, got {container_set!r}")
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {', '.join(PROFILES)}, got {profile!r}")
    roles = FULL_ROLES if profile == "full" else ROLES
    images: dict[str, Path] = {}
    for role in roles:
        if container_set == "core" and role in ROLES:
            images[role] = container_dir / CORE_IMAGE
        else:
            images[role] = container_dir / f"{role}.sif"
    return images


def placeholders(images: dict[str, Path]) -> dict[str, str]:
    """Return the render_config.py placeholder of each role: IMAGE_<ROLE>."""
    return {f"IMAGE_{role.upper()}": str(path) for role, path in images.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--container-dir", type=Path, required=True)
    parser.add_argument("--set", dest="container_set", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--placeholders", action="store_true", help="print IMAGE_<ROLE>=path")
    args = parser.parse_args(argv)
    try:
        images = role_images(args.container_dir, args.container_set, args.profile)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    pairs = placeholders(images) if args.placeholders else {role: str(path) for role, path in images.items()}
    for name, value in pairs.items():
        print(f"{name}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

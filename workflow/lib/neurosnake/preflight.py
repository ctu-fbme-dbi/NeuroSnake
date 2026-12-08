"""Environment and input preflight checks shared by validate, plan, and run."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .config import RunSpec
from .inputs import CohortInputManifest, resolve_input_cohort
from .tool_options import REGISTRY


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    message: str
    path: str = ""

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def _uses_freesurfer(spec: RunSpec) -> bool:
    for stage in spec.enabled_stages:
        if isinstance(stage, str) and stage.lower().endswith("_fs"):
            return True
        if isinstance(stage, dict):
            values = next(iter(stage.values()))
            if isinstance(values, dict):
                values = values.get("algorithms", values.get("backends", []))
            if "fs" in ([values] if isinstance(values, str) else values):
                return True
    if spec.thalamic_nuclei_reference and spec.thalamic_nuclei_reference.enabled:
        return True
    if spec.WTA_tractography:
        for engine in (spec.WTA_tractography.engines.fsl, spec.WTA_tractography.engines.mrtrix):
            if hasattr(engine, "enabled") and engine.enabled and "fs" in engine.mask_algs:
                return True
        traversal = spec.WTA_tractography.mrtrix_traversal
        if traversal and traversal.enabled and "fs" in traversal.mask_algs:
            return True
    return spec.mask_registration_fs.t1_to_dwi_backend == "fs"


def _placeholder(value: str) -> bool:
    lowered = value.lower()
    return any(token in lowered for token in ("<path", "path_to_", "/..."))


def _path_check(name: str, value: str, *, required: bool = True) -> Check:
    if not value.strip():
        status = "error" if required else "skip"
        return Check(name, status, "path is not configured", value)
    if _placeholder(value):
        return Check(name, "error", "path still contains a configuration placeholder", value)
    path = Path(value).expanduser()
    if not path.exists():
        return Check(name, "error", "path does not exist", str(path))
    return Check(name, "ok", "path exists", str(path.resolve()))


def static_checks(spec: RunSpec) -> list[Check]:
    """Checks that do not inspect the host environment or execute tools."""
    checks = [Check("schema", "ok", "whole configuration matches RunSpec 1.0.0")]
    if not spec.enabled_stages and not spec.WTA_tractography:
        checks.append(Check("execution", "warn", "no stages or tractography engines are enabled"))
    else:
        checks.append(Check("execution", "ok", "execution selector is non-empty"))
    if _placeholder(spec.input_path) or _placeholder(spec.output_path):
        checks.append(Check("paths", "warn", "input/output paths contain deployment placeholders"))
    else:
        checks.append(Check("paths", "ok", "input/output paths are concrete"))
    return checks


def full_checks(
    spec: RunSpec,
    *,
    project_root: Path,
    input_manifest: CohortInputManifest | None = None,
) -> list[Check]:
    checks = static_checks(spec)
    checks.append(_path_check("input_path", spec.input_path))
    manifest = input_manifest or resolve_input_cohort(spec, validate_content=True)
    checks.append(
        Check(
            "inputs",
            "ok",
            f"{len(manifest.subjects)} subject(s) satisfy the {manifest.provider} provider contract; "
            f"route={'multishell' if manifest.multishell else 'single_shell'}",
            str(Path(spec.input_path).expanduser().resolve()),
        )
    )
    checks.extend(
        Check("inputs", "warn", warning, str(Path(spec.input_path).expanduser()))
        for warning in manifest.warnings
    )
    checks.append(_path_check("masks.path", spec.masks.path))
    if spec.oasis_brain_masks_ants:
        checks.append(_path_check("oasis_brain_masks_ants", spec.oasis_brain_masks_ants))
    if spec.fsl_templates:
        checks.append(_path_check("fsl_templates", spec.fsl_templates))

    output = Path(spec.output_path).expanduser()
    output_parent = output if output.exists() else output.parent
    while not output_parent.exists() and output_parent != output_parent.parent:
        output_parent = output_parent.parent
    if _placeholder(spec.output_path):
        checks.append(Check("output_path", "error", "path contains a placeholder", spec.output_path))
    elif output_parent.exists() and output_parent.is_dir():
        checks.append(Check("output_path", "ok", "an existing output ancestor is available", str(output_parent)))
    else:
        checks.append(Check("output_path", "error", "output parent does not exist", str(output_parent)))

    for module in ("pydantic", "yaml", "snakemake", "nibabel", "numpy"):
        status = "ok" if importlib.util.find_spec(module) else "error"
        checks.append(Check(f"python:{module}", status, "module is importable" if status == "ok" else "module is not importable"))

    if spec.singularity.enabled:
        container_runtime = shutil.which("apptainer") or shutil.which("singularity")
        checks.append(Check("container_runtime", "ok" if container_runtime else "error", container_runtime or "apptainer/singularity not found on PATH"))
        for key in (
            "fsl", "mrtrix", "ants", "synthstrip", "freesurfer", "synthmorph",
            "freesurfer_fsl_ants", "bash_python", "mrtrix_ants",
        ):
            raw = getattr(spec.singularity, key)
            if raw:
                checks.append(_path_check(f"singularity.{key}", raw))
        if container_runtime:
            image_by_suite = {
                "fsl": spec.singularity.fsl,
                "mrtrix": spec.singularity.mrtrix,
                "ants": spec.singularity.ants,
                "freesurfer": spec.singularity.freesurfer,
            }
            for suite in REGISTRY:
                configured_commands = getattr(spec.tool_options, suite).root
                for command_name, configured in configured_commands.items():
                    if not configured.defaults and not configured.contexts:
                        continue
                    image = image_by_suite[suite]
                    if not image or not Path(image).expanduser().is_file():
                        continue
                    definition = REGISTRY[suite][command_name]
                    help_flag = "-help" if suite == "mrtrix" else "--help"
                    try:
                        result = subprocess.run(
                            [container_runtime, "exec", image, definition.executable, help_flag],
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=30, check=False,
                        )
                    except (OSError, subprocess.TimeoutExpired) as exc:
                        checks.append(Check(
                            f"interface:{suite}.{command_name}", "error",
                            f"container help probe failed: {exc}", image,
                        ))
                        continue
                    output = result.stdout or ""
                    if result.returncode:
                        summary = output.strip().splitlines()[-1] if output.strip() else "no diagnostic output"
                        checks.append(Check(
                            f"interface:{suite}.{command_name}", "error",
                            f"container help probe exited {result.returncode}: {summary}", image,
                        ))
                        continue
                    configured_names = set(configured.defaults)
                    for values in configured.contexts.values():
                        configured_names.update(values)
                    missing_flags = sorted(
                        REGISTRY[suite][command_name].options[name].flag
                        for name in configured_names
                        if REGISTRY[suite][command_name].options[name].flag
                        and REGISTRY[suite][command_name].options[name].flag not in output
                    )
                    status = "ok" if output and not missing_flags else "error"
                    message = (
                        "configured options are present in container help"
                        if status == "ok"
                        else "container help is missing configured flags: " + ", ".join(missing_flags)
                    )
                    checks.append(Check(f"interface:{suite}.{command_name}", status, message, image))

    if _uses_freesurfer(spec):
        checks.append(_path_check("singularity.fs_license", spec.singularity.fs_license))
    else:
        checks.append(Check("singularity.fs_license", "skip", "FreeSurfer is not selected"))

    snakefile = project_root / "workflow/NeuroSnake.smk"
    checks.append(Check("snakefile", "ok" if snakefile.is_file() else "error", "workflow entrypoint found" if snakefile.is_file() else "workflow entrypoint missing", str(snakefile)))
    return checks


def errors(checks: Iterable[Check]) -> list[Check]:
    return [check for check in checks if check.status == "error"]

"""The demo maps each image role to a file of the core or the per-tool image set."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "demo"
CONTAINER_SET = DEMO / "container_set.py"
RENDER = DEMO / "render_config.py"
RECORD = DEMO / "record_containers.py"
ROLES = ("fsl", "ants", "bash_python", "mrtrix_with_fsl", "mrtrix_with_ants")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


container_set = _load("container_set_under_test", CONTAINER_SET)


def test_core_set_maps_every_role_to_one_image(tmp_path):
    images = container_set.role_images(tmp_path, "core", "fast")

    assert tuple(images) == ROLES
    assert set(images.values()) == {tmp_path / "neurosnake-core.sif"}


def test_full_core_set_adds_the_freesurfer_image(tmp_path):
    images = container_set.role_images(tmp_path, "core", "full")

    assert tuple(images) == (*ROLES, "freesurfer_fsl_ants")
    assert images["freesurfer_fsl_ants"] == tmp_path / "freesurfer_fsl_ants.sif"
    assert images["fsl"] == tmp_path / "neurosnake-core.sif"


def test_split_set_maps_each_role_to_its_file(tmp_path):
    images = container_set.role_images(tmp_path, "split", "full")

    assert images == {role: tmp_path / f"{role}.sif" for role in (*ROLES, "freesurfer_fsl_ants")}


def test_placeholders_name_each_role():
    images = {"fsl": Path("/c/a.sif"), "mrtrix_with_fsl": Path("/c/b.sif")}

    assert container_set.placeholders(images) == {
        "IMAGE_FSL": "/c/a.sif",
        "IMAGE_MRTRIX_WITH_FSL": "/c/b.sif",
    }


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--set", "bogus", "--profile", "fast"], "core, split"),
        (["--set", "core", "--profile", "huge"], "fast, full"),
    ],
)
def test_unknown_set_or_profile_is_rejected(tmp_path, arguments, message):
    completed = subprocess.run(
        [sys.executable, str(CONTAINER_SET), "--container-dir", str(tmp_path), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2
    assert message in completed.stderr


def test_cli_prints_role_and_placeholder_pairs(tmp_path):
    def run(*extra: str) -> list[str]:
        completed = subprocess.run(
            [sys.executable, str(CONTAINER_SET), "--container-dir", str(tmp_path),
             "--set", "core", "--profile", "fast", *extra],
            capture_output=True,
            text=True,
            check=True,
        )
        return completed.stdout.splitlines()

    core = str(tmp_path / "neurosnake-core.sif")
    assert run() == [f"{role}={core}" for role in ROLES]
    assert run("--placeholders")[0] == f"IMAGE_FSL={core}"


def _base_values(tmp_path: Path) -> list[str]:
    return [
        f"DEMO_DIR={tmp_path}/phantom",
        f"DEMO_OUTPUT={tmp_path}/output",
        "CONTAINER_RUNTIME=apptainer",
        f"NEUROSNAKE_ROOT={ROOT}",
    ]


def test_render_requires_image_placeholders_present_in_template(tmp_path):
    output = tmp_path / "config.yaml"
    images = container_set.placeholders(container_set.role_images(tmp_path, "core", "fast"))
    missing = [f"{name}={value}" for name, value in images.items() if name != "IMAGE_FSL"]

    refused = subprocess.run(
        [sys.executable, str(RENDER), str(DEMO / "config_demo.yaml"), str(output),
         *_base_values(tmp_path), *missing],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode == 2
    assert "IMAGE_FSL" in refused.stderr

    accepted = subprocess.run(
        [sys.executable, str(RENDER), str(DEMO / "config_demo.yaml"), str(output),
         *_base_values(tmp_path), *[f"{name}={value}" for name, value in images.items()]],
        capture_output=True,
        text=True,
        check=False,
    )
    assert accepted.returncode == 0, accepted.stderr
    singularity = yaml.safe_load(output.read_text(encoding="utf-8"))["singularity"]
    core = str(tmp_path / "neurosnake-core.sif")
    for key in ("fsl", "mrtrix", "mrtrix_ants", "ants", "bash_python"):
        assert singularity[key] == core


def test_record_containers_accepts_one_path_under_several_names(tmp_path):
    image = tmp_path / "neurosnake-core.sif"
    image.write_bytes(b"core image\n")
    output = tmp_path / "containers.json"

    subprocess.run(
        [sys.executable, str(RECORD), "--output", str(output), *[f"{role}={image}" for role in ROLES]],
        check=True,
    )

    records = json.loads(output.read_text(encoding="utf-8"))
    assert [record["name"] for record in records] == list(ROLES)
    assert len({record["sha256"] for record in records}) == 1
    assert {record["path"] for record in records} == {str(image.resolve())}


def _count_calls(monkeypatch, module, attribute: str) -> list[Path]:
    calls: list[Path] = []
    original = getattr(module, attribute)

    def counting(path):
        calls.append(Path(path))
        return original(path)

    monkeypatch.setattr(module, attribute, counting)
    return calls


def test_record_containers_hashes_a_shared_image_once(tmp_path, monkeypatch):
    record = _load("record_containers_under_test", RECORD)
    image = tmp_path / "neurosnake-core.sif"
    image.write_bytes(b"core image\n")
    calls = _count_calls(monkeypatch, record, "sha256_file")

    records = record.build_records([f"{role}={image}" for role in ROLES])

    assert len(records) == len(ROLES)
    assert calls == [image.resolve()]


def test_verifier_hashes_a_shared_image_once(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(DEMO))
    verify = importlib.import_module("verify_demo")
    image = tmp_path / "neurosnake-core.sif"
    image.write_bytes(b"core image\n")
    digest = verify._sha256_file(image)
    entries = [
        {"name": role, "path": str(image), "sha256": digest, "size_bytes": image.stat().st_size}
        for role in ROLES
    ]
    demo = SimpleNamespace(
        run_files=lambda: [],
        log=lambda: None,
        containers=lambda: entries,
        required_containers=ROLES,
        recompute_containers=True,
    )
    calls = _count_calls(monkeypatch, verify, "_sha256_file")

    verify._check_run_directory(demo)

    assert calls == [image]

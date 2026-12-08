import os
import subprocess
import sys
import textwrap
from pathlib import Path

import nibabel as nib
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
TARGET_SCRIPT = ROOT / "workflow/scripts/build_target_parcellation.py"


def _write_image(path, values):
    image = nib.Nifti1Image(np.asarray(values, dtype=np.float32), np.eye(4))
    image.header.set_xyzt_units("mm")
    nib.save(image, path)


def test_target_builder_imports_shared_core_from_snakemake_script_copy(tmp_path):
    seed = tmp_path / "seed.nii.gz"
    first = tmp_path / "first.nii.gz"
    second = tmp_path / "second.nii.gz"
    _write_image(seed, np.ones((2, 1, 1)))
    _write_image(first, np.asarray([[[8.0]], [[1.0]]]))
    _write_image(second, np.asarray([[[2.0]], [[9.0]]]))
    output = tmp_path / "result/S1/fsl/left_ants_competitive"
    snakefile = tmp_path / "Snakefile"
    snakefile.write_text(
        textwrap.dedent(
            f"""
            rule all:
                input:
                    {str(output)!r}

            rule build:
                input:
                    raw_maps={[str(first), str(second)]!r},
                    seed={str(seed)!r},
                output:
                    out_dir=directory({str(tmp_path / 'result')!r} + "/{{subject}}/{{engine}}/{{hemisphere}}_{{alg}}_competitive")
                params:
                    target_rows=[
                        {{"compartment": "test", "source_target_id": "first", "comparison_target_id": "first"}},
                        {{"compartment": "test", "source_target_id": "second", "comparison_target_id": "second"}},
                    ],
                    mode="competitive",
                    connectivity_weighting="",
                    raw_unit="probtrackx_samples",
                    minimum_total_connectivity=0.0,
                    minimum_dominant_probability=None,
                    minimum_margin=None,
                    tie_tolerance=1e-7,
                script:
                    {str(TARGET_SCRIPT)!r}
            """
        )
    )

    environment = os.environ.copy()
    environment["XDG_CACHE_HOME"] = str(tmp_path / "cache")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "snakemake",
            "--snakefile",
            str(snakefile),
            "--cores",
            "1",
            "--directory",
            str(tmp_path),
            "--quiet",
        ],
        text=True,
        capture_output=True,
        check=False,
        env=environment,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (output / "target_manifest.tsv").is_file()
    assert (output / "left_target_assignment_state.nii.gz").is_file()

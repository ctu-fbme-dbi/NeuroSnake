"""Reproduce the Snakemake-generated script execution seam, not importlib only."""
import io
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from snakemake.script import PythonScript

SCRIPTS = Path(__file__).resolve().parents[1]


def test_p3_seal_script_compiles_after_real_snakemake_preamble_writer():
    fd = io.BytesIO()
    PythonScript.write_script(SimpleNamespace(source=(SCRIPTS/'seal_p3_bundle.py').read_text()),
                              'import sys\n# synthetic Snakemake context\n', fd)
    compile(fd.getvalue(), '<generated-snakemake-script>', 'exec')


def test_p3_seal_bootstrap_uses_original_scriptdir_in_relocated_copy(tmp_path):
    # Disable scientific execution only; exercise all real imports/bootstrap in
    # a fresh interpreter where workflow/lib is not already on sys.path.
    source = (SCRIPTS/'seal_p3_bundle.py').read_text().replace(
        '_run_from_snakemake(snakemake)  # noqa: F821',
        'print("SEAL_IMPORT_OK")')
    source = source.replace('from __future__ import annotations\n', '')
    generated = tmp_path/'.snakemake/scripts/generated.py'
    generated.parent.mkdir(parents=True)
    generated.write_text(
        'import sys\nfrom types import SimpleNamespace\n'
        f'sys.path.insert(0, {str(SCRIPTS)!r})\n'
        f'snakemake = SimpleNamespace(scriptdir={str(SCRIPTS)!r})\n' + source)
    result = subprocess.run([sys.executable,'-I',str(generated)], capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'SEAL_IMPORT_OK'

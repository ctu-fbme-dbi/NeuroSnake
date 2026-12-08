"""cluster/submit.sh refuses a P3 MRtrix run whose --cpus cannot fit the frozen tckgen threads."""

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_submit  # noqa: E402
from test_submit import config_file, run_submit  # noqa: E402

study = test_submit.study  # re-export the pytest fixture


def p3_native_config(study):
    path = config_file(study)
    raw = yaml.safe_load(path.read_text())
    raw["tckgen"]["profile"] = "p3_native_union_stop"
    raw["tckgen"]["threads"] = 18
    raw["WTA_tractography"]["engines"]["mrtrix"] = {
        "enabled": True,
        "mask_algs": ["fsl"],
        "target_types": ["single"],
        "modes": ["competitive"],
    }
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def test_p3_native_tckgen_needs_cpus_for_threads_plus_reserve(study):
    config = p3_native_config(study)
    short = run_submit(study, "--config", config, "--subjects", "all", "--cpus", "16", "--preview")

    assert short.returncode == 2
    assert "P3 tckgen needs exactly 18 threads" in short.stderr
    assert "--cpus >= 20" in short.stderr
    assert not study["log"].exists()
    assert not (study["output"] / ".neurosnake").exists()

    enough = run_submit(study, "--config", config, "--subjects", "all", "--cpus", "20", "--preview")
    assert enough.returncode == 0, enough.stderr

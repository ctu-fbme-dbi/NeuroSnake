"""Shell table of the preprocessed DWI: the worked example stage `dwi_shell_summary`.

Host Python only; no container. Reads the b-values that go with the
preprocessed series (`eddy/dwi_unbiased.bval`) and writes `shells.tsv` and
`shells.json` under `dwi_summary/`.
"""

# Snakemake prepends code to `script:` files, so `from __future__` imports cannot be used here.

import json
from pathlib import Path

from neurosnake_bootstrap import add_workflow_lib

add_workflow_lib(__file__, globals().get("snakemake"))

SCHEMA = "neurosnake.dwi-shell-summary.v1"
B0_LIMIT = 50


def shell_of(bvalue: float) -> int:
    """Nominal shell of one b-value: 0 for b0, else the nearest 100 s/mm2.

    Same rule as ``neurosnake.inputs._nonzero_shells``, which the pipeline
    uses for multishell detection.
    """
    if bvalue < B0_LIMIT:
        return 0
    return int(round(float(bvalue) / 100.0) * 100)


def shell_table(bvalues) -> list[tuple[int, int]]:
    counts: dict[int, int] = {}
    for bvalue in bvalues:
        shell = shell_of(bvalue)
        counts[shell] = counts.get(shell, 0) + 1
    return sorted(counts.items())


def read_bvals(path: str | Path) -> list[float]:
    values = [float(item) for item in Path(path).read_text(encoding="utf-8").split()]
    if not values:
        raise ValueError(f"gradient table has no b-values: {path}")
    return values


def write_shell_summary(bval_path, tsv_path, json_path) -> list[tuple[int, int]]:
    bvalues = read_bvals(bval_path)
    rows = shell_table(bvalues)
    tsv = Path(tsv_path)
    tsv.parent.mkdir(parents=True, exist_ok=True)
    tsv.write_text(
        "b_value\tvolumes\n" + "".join(f"{b}\t{n}\n" for b, n in rows),
        encoding="utf-8",
    )
    record = {
        "schema_version": SCHEMA,
        "source": "eddy/dwi_unbiased.bval",
        "volume_count": len(bvalues),
        "shells": [{"b_value": b, "volumes": n} for b, n in rows],
    }
    Path(json_path).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return rows


if "snakemake" in globals():
    write_shell_summary(
        snakemake.input.bvals,  # noqa: F821
        snakemake.output.tsv,  # noqa: F821
        snakemake.output.json,  # noqa: F821
    )

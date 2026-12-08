"""Write one fail-closed NeuroSnake seal for a completed MRtrix P3 bundle."""

# Snakemake prepends code to `script:` files, so `from __future__` imports cannot be used here.

from pathlib import Path

from neurosnake_bootstrap import add_workflow_lib

add_workflow_lib(__file__, globals().get("snakemake"))

from neurosnake.p3_maps import write_p3_bundle_seal  # noqa: E402


def _paths(value: object) -> list[str]:
    if isinstance(value, (str, bytes, Path)):
        return [str(value)]
    return [str(path) for path in value]


def _run_from_snakemake(snakemake) -> None:
    write_p3_bundle_seal(
        bundle_dir=str(snakemake.input.postanalysis),
        output_path=str(snakemake.output.seal),
        source_roles=[str(role) for role in snakemake.params.source_roles],
        source_paths=_paths(snakemake.input.provenance_sources),
        producer_contract=dict(snakemake.params.producer_contract),
        implementation_root=str(snakemake.params.implementation_root),
        union_audit_tck=str(snakemake.input.union_violations),
        union_audit_info=str(snakemake.input.union_info),
        midline_audit_tck=str(snakemake.input.midline_violations),
        midline_audit_info=str(snakemake.input.midline_info),
    )


if "snakemake" in globals():
    _run_from_snakemake(snakemake)  # noqa: F821

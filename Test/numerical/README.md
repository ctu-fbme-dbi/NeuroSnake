# Container numerical fixtures

These fixtures execute small compartment-assignment arrays with the configured
FSL and MRtrix container images. They are separate from the fast suite because
they require a working Apptainer/Singularity runtime.

```bash
conda run -n neurosnake python Test/numerical/run_wta_backend_fixture.py
conda run -n neurosnake python Test/numerical/run_winning_tail_backend_fixture.py
```

The WTA fixture checks positive support, threshold boundaries, tie tolerance,
unique-winner masking, declared labels, zero support, and FSL/MRtrix arithmetic
parity against independent TSV cases. Result JSON records the executed SIF
SHA-256.

The winning-tail fixture checks the legacy two-compartment confidence-tail
arithmetic, including a tie case that must remain outside the declared label
domain.

These are numerical backend tests. They do not validate Snakemake wiring,
whole-pipeline execution, tractography anatomy, or scientific conclusions.

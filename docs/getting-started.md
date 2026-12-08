# Quick start

This path validates a clean checkout and runs the synthetic CPU example. For
dependency and container details, see [Installation](installation.md).

## 1. Create and install the environment

```bash
conda env create -f environment.yaml
conda activate neurosnake
python -m pip install -e .
neurosnake --version
```

Without conda, see [Without conda](installation.md#without-conda) for the pip route.

After an update to `environment.yaml`:

```bash
conda env update --name neurosnake --file environment.yaml
python -m pip install -e .
```

## 2. Validate the synthetic demo

```bash
bash demo/run_demo.sh
```

This is the same `neurosnake plan` a study uses: it resolves the demo
configuration, validates its synthetic input roles, and prints the Snakemake DAG
without running scientific jobs.

## 3. Execute the CPU demo

Build the required images once:

```bash
bash workflow/scripts/build_containers.sh --profile demo
```

Then execute and verify. The execution is the `neurosnake run` a study uses, with the
container binds and reference images supplied by the demo (a study
[sets them itself](running.md#let-the-containers-see-your-directories)). Its attempt record is written under the run directory's `output/.neurosnake/attempts/`:

```bash
bash demo/run_demo.sh --execute
```

The demo intentionally selects CPU BedpostX and CPU ProbtrackX. A GPU is not
required.

## 4. Prepare a real configuration

Choose one input route:

- custom subject directories;
- optional BIDS discovery through PyBIDS; or
- staged official HCP preprocessed products.

Copy `workflow/configs/config.yaml` to a study-owned location, replace the
`/data/neurosnake/...` examples, and freeze that file for the cohort. The
[configuration reference](configuration.md) describes every major block.

Before any real execution:

```bash
neurosnake validate --config /data/study/config.yaml
neurosnake plan --config /data/study/config.yaml
```

Review the resolved subjects, paths, backends, stage inventory, and resource
budget. Execute only after the plan represents the intended method:

```bash
neurosnake run --config /data/study/config.yaml --cores 4 --gpu-count 0 --gpu-slots 0
neurosnake report --config /data/study/config.yaml
```

The example core count is a scheduling choice.

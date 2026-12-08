# Examples

## Human example: one HCP Young Adult subject

`hcp_thalamus.yaml` is the study file for one HCP Young Adult subject
(placeholder `subject01`) in raw LR/RL form. It runs the thalamus preset with both tractography engines,
GPU BedpostX and GPU probtrackx. The file is an overlay: the dataset, the
environment and the preset supply the rest.

The thalamus preset runs the MRtrix3 engine with exactly 18 `tckgen` threads. `plan` and
`run` refuse fewer cores: 18 on a workstation (`--cores 18`), and 20 on a cluster
(`--cpus 20`, the 18 threads plus 2 for Snakemake).

| Layer | Source | Supplies |
| --- | --- | --- |
| dataset | `--dataset hcp` (`workflow/configs/datasets/hcp.yaml`) | raw LR/RL acquisition, HCP_1200 readout, multishell |
| environment | `--environment wsl` (`workflow/configs/environments/wsl.yaml`) | local runtime and default container paths |
| combo | `--combo thalamus` (`workflow/configs/combos/thalamus.yaml`) | thalamus masks, stages and tractography |
| overlay | `examples/hcp_thalamus.yaml` | your paths, the subject, GPU settings and BedpostX |

The configuration generator can produce the same settings: choose the `hcp` overlay and the `thalamus` preset, then set the subject, GPU BedpostX and GPU probtrackx under Advanced.

HCP data are not distributed with NeuroSnake. Obtain them under the
[HCP data use terms](https://humanconnectome.org/study/hcp-young-adult/data-use-terms)
and include the acknowledgement those terms require in publications.

Edit `examples/hcp_thalamus.yaml` before you run anything: replace the
`/data/study` paths, and replace the placeholder `subject01` with your own HCP
subject identifier, also in the cluster command below.

### Workstation

`--config` cannot be combined with `--dataset`, `--environment` or `--combo`, so
the study file is passed with `--overlay`, which is applied last. `wsl` is the
portable local environment overlay and works on any Linux workstation; the study
file overrides its paths.

```bash
neurosnake validate --dataset hcp --environment wsl --combo thalamus \
  --overlay examples/hcp_thalamus.yaml
neurosnake plan --dataset hcp --environment wsl --combo thalamus \
  --overlay examples/hcp_thalamus.yaml \
  --profile profiles/singularity/gpu --cores 18 --gpu-count 1 --gpu-slots 1
neurosnake run --dataset hcp --environment wsl --combo thalamus \
  --overlay examples/hcp_thalamus.yaml \
  --profile profiles/singularity/gpu --cores 18 --gpu-count 1 --gpu-slots 1
```

Run `plan` before `run` and read the job list.

Run time: the MRtrix P3 post-analysis rules (`postanalysis_native_target_stop_mrtrix_st_competitive`
and `_ct_competitive`) take one core and 4 GB each (`workflow/configs/resources.yaml`).
The two rules are the slowest part of this example (about 14–19 h per cell on
one core; 6 cells: 2 hemispheres x 3 registration back ends).

### Cluster

`cluster/submit.sh` accepts one study file with `--config` and has no
`--overlay`. Compose the same layers into one file, then submit it. The
composed file is a snapshot: compose it again after you edit the study file. It
says `runtime.mode: local`; the cluster job sets the cluster mode when it stages
the run, so leave it as it is.

```bash
python workflow/scripts/compose_config.py --output /data/study/hcp_thalamus.yaml \
  workflow/configs/base.yaml workflow/configs/datasets/hcp.yaml \
  workflow/configs/environments/wsl.yaml workflow/configs/resources.yaml \
  workflow/configs/combos/thalamus.yaml examples/hcp_thalamus.yaml

bash cluster/submit.sh --config /data/study/hcp_thalamus.yaml \
  --subjects subject01 --hook hcp_raw --gpus 1 --cpus 20 --preview
```

Submit in three steps: first `--preview` (prints the batch plan and the
scheduler commands, submits nothing), then the same command with `--plan`, then
the same command without a mode flag. `--hook hcp_raw` stages each subject from
the raw HCP folder (`cluster/hooks/hcp_raw.sh`); see
[Cluster data hooks](../docs/cluster-hooks.md).

BedpostX and probtrackx stay on GPU only because the study file enables
`bedpostx_gpu` and sets `probtrackx_compute: gpu`. Do not enable `bedpostx_cpu`
in the same file.

### Checks without the data

```bash
neurosnake validate --static --format json --dataset hcp --environment wsl \
  --combo thalamus --overlay examples/hcp_thalamus.yaml
```

`Test/docs/test_examples.py` runs this check, and asserts both engines, the GPU
settings and the thalamus targets.

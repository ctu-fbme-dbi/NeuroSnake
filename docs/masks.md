# Masks

NeuroSnake is mask-driven. Seed, target, exclusion, and brain-mask identity are
part of the scientific method and are recorded in the effective configuration
and output provenance.

## Spatial contract

Source seed and target masks are normally defined in a standard or anatomical
space and transformed into each subject's diffusion space. Before use, inspect:

- image readability and finite values;
- affine, voxel size, orientation, and intended coordinate space;
- binary support and non-empty volume;
- hemisphere and anatomical extent;
- overlap among targets and exclusions;
- registered alignment on the subject's native diffusion reference.

Registration backend outputs remain separate. Agreement among ANTs, FSL, and
FreeSurfer-derived masks is sensitivity evidence, not proof that one is true.

## Configuration

```yaml
masks:
  path: /data/study/masks
  exclusion_mask_dir:
    path: /data/study/masks/avoid
  left:
    seed_mask:
      name: thalamus
      path: seeds/thalamus_left.nii.gz
    target_mask_dir:
      thalamus:
        path: targets/left
  right:
    seed_mask:
      name: thalamus
      path: seeds/thalamus_right.nii.gz
    target_mask_dir:
      thalamus:
        path: targets/right
```

Seed and target paths are resolved relative to `masks.path` unless
absolute. Every name in `pipeline_settings.compartments` must have a
target directory for each selected hemisphere.

Target discovery uses sorted `.nii.gz` basenames. Filesystem order is
never used as a scientific ordering rule; manifests record the resolved order.

## Seed masks

The seed defines the voxels to classify or sample. Use one non-empty binary
mask per selected hemisphere. Avoid overlap across hemispheres unless the study
explicitly intends it.

NeuroSnake writes registered and ventricular-corrected seed products under
`masks_dwi/seed_masks`. Inspect those final masks, not only the source
atlas.

## Target masks

Individual-target designs retain each file as a channel. Composite designs
aggregate all target files within a configured compartment. See
[Target design](tractography-target-strategy.md).

Before freezing targets:

1. version their source and label definitions;
2. document any thresholding or morphological operations;
3. check overlap and resolve ambiguous membership;
4. inspect registered volume and location per subject;
5. record target exclusions and ordering;
6. plan sensitivity to volume, distance, and registration where relevant.

Target size and distance can affect tractography. Do not assume within-voxel
normalization removes all such effects.

### Probabilistic atlases in categorical designs

When several probabilistic atlas areas are collapsed into mutually exclusive
tractography targets, freeze the conversion rule before inspecting outcome
maps. For a maximum-probability design, determine the winner across the full
declared atlas first and only then roll winning areas into target classes. A
pairwise comparison among selected areas is a different rule: it can assign an
area even where an omitted atlas label has greater probability.

Record the probability cutoff, treatment of all-zero voxels, and exact tie
policy. Ties confined to areas that roll up to the same target may be retained;
ties spanning targets should remain ambiguous unless a separately justified
rule resolves them. Do not fill unsupported regions by nearest labelled voxel
solely to preserve the volume of an older mask. Such a fill is an anatomical
extrapolation, not ordinary nearest-neighbour resampling of an already discrete
label image.

For categorical winner-take-all analyses, require the final target masks to be
pairwise disjoint. If overlapping targets are scientifically intended, treat
the result as a non-exclusive connectivity design and interpret it accordingly.

## Exclusion masks

`masks.exclusion_mask_dir.path` contains masks that trajectories must
avoid. Enable a registration-family stage matching each tractography mask
family:

```yaml
enabled_stages:
  - exclusion_masks_ants
  - exclusion_masks_fsl
```

Exclusions are scientific constraints. Record their source, space, and
post-registration support, and inspect that they do not erase the seed or all
valid seed-target paths.

## Midline exclusion

```yaml
midline_exclusion:
  source: generated
  generated_with: fsl
  name: midline_plane.MNI
  include_other_exclusions: true
midline_mask:
  half_width_voxels: 2
```

`source` may be `auto`, `generated`,
`existing`, or `supplied_dwi`. A supplied path is required
for the corresponding supplied route. Check the native-grid mask and record
its width; changing it changes the allowed tractography paths.

## Diffusion brain masks

`pipeline_settings.dwi_brain_mask` can use one provider everywhere:

```yaml
pipeline_settings:
  dwi_brain_mask: ants
```

or an explicit per-consumer mapping:

```yaml
pipeline_settings:
  dwi_brain_mask:
    bedpostx: ants
    fsl_tractography: fsl
    quant: fsl
```

Accepted providers are `ants`, `fsl`, and
`synthstrip`. A mapping gives each consumer its own provider, which can differ;
a scalar intentionally harmonizes consumers. Neither choice
should be changed mid-study.

## ANTs CSF selection

The ANTs brain-extraction route includes a deterministic Atropos CSF-selection
policy with posterior, intensity, spatial, component, and voxel-count checks.
Parameters live under
`pipeline_settings.atropos_csf_selection`. Keep defaults unless a
study-specific validation justifies a change, and retain the resulting warnings
and selected-class evidence.

The selected CSF class is thresholded at `posterior_threshold` and limited to the
brain mask eroded by one voxel. The erosion removes only the outer rim of the brain
mask, where scalp or other extracerebral signal can be classified as CSF.
`ventricle_mask` then sets which of this CSF trims the seeds:

| `ventricle_mask` | Ventricle mask (`masks/vent_T1.nii.gz`) |
|---|---|
| `interior_csf` (default) | all of it, as the FSL and FreeSurfer routes subtract all CSF of their tissue segmentation |
| `largest_component` | only its largest connected piece, the rule before 1.0.0 |

```yaml
pipeline_settings:
  atropos_csf_selection:
    ventricle_mask: interior_csf
```

With `largest_component`, ventricles that are not connected in the segmentation
can be trimmed on one side only, without a warning. Use it only to reproduce
results made before 1.0.0. `Atropos_CSF_selection.json` records the choice
(`ventricle_mask`) and the size of the mask (`ventricle_voxels`).

An output tree made before 1.0.0 keeps its old ventricle mask when you resume it,
because the profiles rerun a finished step only when its inputs are newer
(`rerun-triggers: mtime`). Its `Atropos_CSF_selection.json` has no `ventricle_mask`
key. To give such a tree the new default, rerun `remove_ventricular_atrophy_ants`
and the steps after it (`--forcerun remove_ventricular_atrophy_ants`); this can
change the corrected seeds and therefore the tractography. To keep its results, set
`ventricle_mask: largest_component`.

## Mask provenance

For publication or review preserve:

- source image and licence/citation;
- checksum and version;
- label definition and hemisphere;
- source coordinate space;
- registration backend and transform chain;
- interpolation and thresholding;
- pre/post-registration volume and overlap QC;
- exclusion and midline policy.

Do not distribute restricted atlas or participant-derived masks merely because
they are referenced by an open configuration.

## Thalamus preset masks

The thalamus preset (`workflow/configs/combos/thalamus.yaml`) reads one seed per
hemisphere and seven cortical targets per hemisphere, under the mask root:

- `thalamic_new/seeds/L_thalamus_seed.nii.gz` and `thalamic_new/seeds/R_thalamus_seed.nii.gz`;
- `thalamic_new/targets/left/` and `thalamic_new/targets/right/`, one file per
  target: motor, occipital, parietal, prefrontal, premotor, somatosensory and
  temporal.

Every file is a non-empty binary NIfTI volume in MNI space at 1 mm, as the
mask-validation step in the masks page requires (binary support and non-empty
volume).

### Building the masks

The masks are built from FSL's Harvard-Oxford atlas by
`workflow/scripts/build_thalamus_masks.py`, using the recipe
`workflow/configs/masks/thalamus_harvard_oxford_recipe.json`. The script reads the
atlas files named in the recipe and writes the seed and target folders above to a
new output folder.

The recipe holds:

- the cortical and subcortical images, in the atlas folder `HarvardOxford`
  (`HarvardOxford-cort-maxprob-thr25-1mm.nii.gz`,
  `HarvardOxford-sub-maxprob-thr25-1mm.nii.gz`), and their label XML files,
  which FSL keeps in the atlas directory itself;
- `probability_threshold`: `null` for the maxprob images used here. A 4-D
  probability image needs an integer threshold from 0 to 100;
- `midline_voxels`: where voxels with world x = 0 go (`left`, `right` or
  `exclude`). Voxels with x < 0 are left, x > 0 is right;
- the seed label of each hemisphere in the subcortical atlas (`Left Thalamus`,
  `Right Thalamus`). Seeds are not split by the midline;
- the cortical label names of each of the seven targets. A target is the union
  of its labels, split by hemisphere. A label can be in more than one target:
  paracingulate gyrus is in both premotor and prefrontal, so those masks of the
  shipped recipe overlap. Edit the recipe when the analysis needs disjoint targets.

With a host FSL installation (`FSLDIR` set, so the atlas is at
`$FSLDIR/data/atlases`):

```bash
python workflow/scripts/build_thalamus_masks.py --output /data/study/masks/thalamic_new
```

With the FSL container. `FSLDIR` is `/opt/fsl` in `neurosnake-core.def` and in
the per-tool `fsl.def`; use the image of `singularity.fsl`. Copy the atlas folder
once, then point the script at the copy:

```bash
mkdir -p /data/study/fsl-atlases
apptainer exec --bind /data/study profiles/containers/neurosnake-core.sif sh -c \
  'cp -r /opt/fsl/data/atlases/HarvardOxford /opt/fsl/data/atlases/HarvardOxford-*.xml /data/study/fsl-atlases/'
python workflow/scripts/build_thalamus_masks.py --atlas-dir /data/study/fsl-atlases \
  --output /data/study/masks/thalamic_new
```

The output folder must not exist or must be empty. The script writes into a
temporary sibling folder and renames it at the end, so a failed run leaves no
partial output. It exits with status 1 and one message line when a label name is
missing from its XML, a mask is empty, the cortical and subcortical images are on
different grids, or the recipe is invalid.

Each run also writes `mask_recipe_receipt.json` into the output folder. It records
the SHA-256 of the recipe and of each atlas image and label XML used (file names
only, no absolute paths), the recipe content, and the voxel count of each mask.
Keep the receipt with the masks.

The shipped recipe builds 16 masks: two seeds, and seven targets per side. Voxels on
the midline plane (x = 0) belong to the right hemisphere.

NeuroSnake ships neither the atlas nor masks derived from it. FSL distributes the
Harvard-Oxford atlas under CC BY-SA 4.0. Obtain it from your FSL installation or the
FSL container.

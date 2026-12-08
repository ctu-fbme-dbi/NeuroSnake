# Default overlays

Files in this directory are curated partial overlays. The compatibility
launcher resolves a combo name here before falling back to
`workflow/configs/combos`.

They are not standalone configurations. Resolution order is:

1. `base.yaml`;
2. dataset overlay;
3. environment overlay;
4. resource overlay;
5. default/combo overlay;
6. user overlays.

`striosome_matrix_waugh.yaml` demonstrates the prespecified
striosome/matrix composite-target route plus probability-tail,
equal-volume, ratio-summary, and tensor-microstructure features. Reverse
tractography remains disabled.

The overlay is a compatibility implementation inspired by the cited method,
not a guarantee of protocol equivalence or anatomical validity. Review every
mask, threshold, engine, weighting, and acquisition choice before adapting it.
See `docs/compartment-quant-stage.md`.

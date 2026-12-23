# Security policy

Report a suspected vulnerability privately through GitHub's security-advisory
feature for `ctu-fbme-dbi/NeuroSnake`. Do not open a public issue containing credentials,
restricted data paths, participant information, or an unpatched exploit.

Include the affected release, component, reproduction conditions, impact, and
a minimal non-sensitive proof when possible.

## Supported versions

Security fixes target the latest tagged release or prerelease. Older research
configurations remain reproducibility records but may require migration to a
supported software version.

## Trust model

A study YAML, a cluster site file, a data hook and expert Snakemake arguments are
executable code run with your privileges. Run only files you wrote or reviewed.

## Downloads during container builds

The container recipes in `profiles/definitions/` download upstream software while an
image is built: ANTs, FreeSurfer and MATLAB Runtime archives, MRtrix3 sources and
base images selected by tag. These downloads are not pinned to checksums. FSL is
copied from a NeuroDesk image that is pinned by its SHA-256 digest, so its content
cannot change without the build failing or the digest changing. Build images on a
machine and network you trust, record the SHA-256 digest of every built image (the
run identity does so), and do not use an image of unknown origin. The brain-extraction
stage pulls `freesurfer/synthstrip:latest` at run time unless `singularity.synthstrip`
names a built image.

## Sensitive material

NeuroSnake configurations, logs, manifests, and reports can reveal filesystem
layout, subject identifiers, source locations, and software versions. Review
them before sharing. Never commit:

- raw or derived participant data;
- access tokens, passwords, private keys, or cloud credentials;
- FreeSurfer licence contents;
- private container registry credentials;
- restricted atlas files.

Checksums and local receipts provide integrity evidence; they do not
de-identify data or authenticate an untrusted publisher.

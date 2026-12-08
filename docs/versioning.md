# Versioning

NeuroSnake uses [Semantic Versioning 2.0.0](https://semver.org/):

```text
MAJOR.MINOR.PATCH[-PRERELEASE]
```

The current release is **1.0.0**.

- **MAJOR** changes incompatible public configuration, CLI, or output
  contracts.
- **MINOR** adds backward-compatible capabilities.
- **PATCH** fixes behavior without intentionally changing a scientific
  contract.

The version is synchronized across `VERSION`, package metadata,
`neurosnake --version`, `CITATION.cff`, CodeMeta, and the documentation.
Container digests and effective configuration remain part of a reproducible
run identity; the software version alone is not sufficient.

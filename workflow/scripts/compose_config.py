#!/usr/bin/env python3
"""Compose an effective NeuroSnake config by deep-merging overlay layers.

Usage:
    compose_config.py --output OUT.yaml LAYER1.yaml LAYER2.yaml ...

Layers merge left-to-right (later wins). Mappings merge key-wise (recursive);
lists and scalars replace wholesale. Keys absent from every layer stay absent
(e.g. `multishell` for clinical datasets, so the Snakefile auto-detects it).
"""
import argparse
import sys

import yaml

from config_stage_selector import (
    canonicalize_stage_selector,
)


def deep_merge(base, override):
    if isinstance(base, dict) and isinstance(override, dict):
        result = dict(base)
        for key, value in override.items():
            result[key] = deep_merge(result[key], value) if key in result else value
        return result
    return override


def compose(paths):
    loaded_layers = []
    for path in paths:
        with open(path) as handle:
            layer = yaml.safe_load(handle) or {}
        loaded_layers.append((path, layer))

    # Normalize selector spelling within each layer before deep-merge. This is
    # essential for ordinary overlay precedence: a later legacy layer must
    # replace an earlier canonical stage list rather than survive as a second
    # key that the runtime silently ignores.
    normalized_layers = []
    for path, layer in loaded_layers:
        normalized_layers.append(
            (
                path,
                canonicalize_stage_selector(
                    layer,
                    source=path,
                    require=False,
                    warn=lambda message: print(
                        f"WARNING: {message}", file=sys.stderr
                    ),
                ),
            )
        )

    merged = {}
    for _, layer in normalized_layers:
        merged = deep_merge(merged, layer)
    return canonicalize_stage_selector(
        merged,
        source="composed config",
        require=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("layers", nargs="+")
    args = parser.parse_args(argv)
    merged = compose(args.layers)
    with open(args.output, "w") as handle:
        yaml.safe_dump(merged, handle, sort_keys=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Shared NeuroSnake contracts.

Keep package import genuinely light: some spatial helpers depend on optional
scientific packages that are not required by the configuration CLI.
"""

from importlib import import_module

__all__ = [
    "ASSIGNMENT_CONTRACT_VERSION",
    "DWI_BRAIN_MASK_CONTRACT_VERSION",
    "SPATIAL_CONTRACT_VERSION",
    "STOCHASTIC_CONTRACT_VERSION",
]

_CONTRACT_MODULES = {
    "ASSIGNMENT_CONTRACT_VERSION": "labels",
    "DWI_BRAIN_MASK_CONTRACT_VERSION": "brain_masks",
    "SPATIAL_CONTRACT_VERSION": "spatial",
    "STOCHASTIC_CONTRACT_VERSION": "stochastic",
}


def __getattr__(name: str):
    if name not in _CONTRACT_MODULES:
        raise AttributeError(name)
    return getattr(import_module(f".{_CONTRACT_MODULES[name]}", __name__), name)

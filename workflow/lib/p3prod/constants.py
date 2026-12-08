"""Frozen mechanics constants; scientific promotion thresholds live elsewhere."""

TARGET_IDS = (
    "motor",
    "occipital",
    "parietal",
    "prefrontal",
    "premotor",
    "somatosensory",
    "temporal",
)
STARTS_PER_VOXEL = 5000
MAX_VOXEL_STEP = 0.25
DEFAULT_TRACKING_STEP_MM = 0.5
DEFAULT_SEED_VERTEX_TOLERANCE_MM = 1.0e-3
# Absorbs float32 round-off of tckgen -output_seeds on oblique grids (worst
# observed 2.7e-6 mm); stays far below one voxel.
DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM = 1.0e-4
# The traversal validation route keeps its own frozen value.
TRAVERSAL_SEED_MASK_BOUNDARY_TOLERANCE_MM = 1.0e-6
DEFAULT_CORE_TIE_TOLERANCE_MM = 1.0e-9
GRID_AFFINE_TOLERANCE = 1.0e-6
SCHEMA_VERSION = "p3-production-analysis.result.v2"
NPZ_SCHEMA_VERSION = "p3-production-analysis.maps.v2"
DYNAMIC_SCHEMA_VERSION = "p3-production-analysis.result.v3"
DYNAMIC_NPZ_SCHEMA_VERSION = "p3-production-analysis.maps.v3"
FROZEN_TARGET_CONTRACT = "frozen-thalamus"
DYNAMIC_TARGET_CONTRACT = "dynamic"
TARGET_CONTRACTS = (FROZEN_TARGET_CONTRACT, DYNAMIC_TARGET_CONTRACT)


class AnalysisError(ValueError):
    """Raised when the production input contract is violated."""

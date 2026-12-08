import numpy as np

from p3prod.masks import Mask


def identity_mask(data):
    affine = np.eye(4, dtype=np.float64)
    return Mask(
        name="seed",
        path="synthetic",
        data=np.asarray(data, dtype=bool),
        affine=affine,
        inverse_affine=affine,
        affine_linear=affine[:3, :3],
    )


def test_resolve_active_index_accepts_closed_voxel_face():
    data = np.zeros((3, 3, 3), dtype=bool)
    data[1, 1, 1] = True
    mask = identity_mask(data)

    index, boundary_resolved = mask.resolve_active_index(
        np.asarray([1.0, 1.0, 1.5]), 0.0
    )

    assert index == (1, 1, 1)
    assert boundary_resolved is True


def test_resolve_active_index_uses_only_declared_numerical_margin():
    data = np.zeros((3, 3, 3), dtype=bool)
    data[1, 1, 1] = True
    mask = identity_mask(data)

    within, resolved = mask.resolve_active_index(
        np.asarray([1.0, 1.0, 1.5000005]), 1.0e-6
    )
    outside, outside_resolved = mask.resolve_active_index(
        np.asarray([1.0, 1.0, 1.500002]), 1.0e-6
    )

    assert within == (1, 1, 1)
    assert resolved is True
    assert outside is None
    assert outside_resolved is False


def test_resolve_active_index_breaks_boundary_ties_deterministically():
    data = np.zeros((3, 3, 3), dtype=bool)
    data[0, 0, 0] = True
    data[0, 1, 0] = True
    mask = identity_mask(data)

    index, boundary_resolved = mask.resolve_active_index(
        np.asarray([0.5, 0.5, 0.5]), 0.0
    )

    assert index == (0, 0, 0)
    assert boundary_resolved is True


def test_default_boundary_tolerance_resolves_float32_seed_round_off():
    """tckgen writes seed coordinates as float32 text. On an oblique DWI grid a
    seed drawn inside an active voxel can land a few 1e-6 mm outside the voxel
    face. The production
    default must absorb that round-off but stay far below one voxel."""

    from p3prod.constants import DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM

    assert DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM == 1.0e-4
    angle = np.deg2rad(7.0)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rotation * 1.25
    affine[:3, 3] = [-90.0, 40.0, 2.0]
    data = np.zeros((3, 3, 3), dtype=bool)
    data[1, 1, 1] = True
    mask = Mask(
        name="seed",
        path="synthetic",
        data=data,
        affine=affine,
        inverse_affine=np.linalg.inv(affine),
        affine_linear=affine[:3, :3],
    )
    face_voxel = np.asarray([1.0, 1.0, 1.5])
    outward_mm = 2.676e-6
    point = (
        affine[:3, :3].dot(face_voxel)
        + affine[:3, 3]
        + np.asarray([0.0, 0.0, outward_mm])
    )

    old, old_resolved = mask.resolve_active_index(point, 1.0e-6)
    new, new_resolved = mask.resolve_active_index(
        point, DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM
    )
    far, _ = mask.resolve_active_index(
        point + np.asarray([0.0, 0.0, 2.0e-4]),
        DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM,
    )

    assert old is None and old_resolved is False
    assert new == (1, 1, 1) and new_resolved is True
    assert far is None

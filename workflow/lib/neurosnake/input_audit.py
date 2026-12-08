"""Read-only audit of raw two-phase DWI inputs, before any compute.

Standard library only, so the same file runs on a login node, at the top of a
PBS job (``python3 -I input_audit.py ...``) and inside ``neurosnake`` preflight.

It answers, in seconds per subject, the questions whose late answers cost
whole cluster jobs:

* ``INPUT_PHASE_VOLUME_MISMATCH`` - the two phase-encoding series differ in
  length. ``dwifslpreproc -rpe_all`` splits the concatenated series in the
  middle: an odd total stops after denoising ("input image must contain an even
  number of volumes"), an even total with unequal halves is accepted and
  assigns the wrong phase encoding to some volumes.
* ``INPUT_PHASE_GRADIENT_MISMATCH`` - equal lengths, but volume *i* of one
  series is not the same diffusion weighting as volume *i* of the other.
* ``INPUT_COUNT_MISMATCH`` - image volumes, b-values and b-vectors disagree.
* ``INPUT_QFORM_SFORM_CONFLICT`` - coded qform and sform differ beyond the
  grid policy, classified as ``quaternion_precision`` (the qform is the
  float32-quaternion encoding of the same sform; its matrix error grows as
  1/a for rotations near 180 degrees) or ``conflict`` (different transforms).


Acquisition checks that need no image data (headers, gradient tables, JSON
sidecars), added for clinical cohorts:

* ``INPUT_NO_B0``, ``INPUT_NO_DIFFUSION_WEIGHTING``, ``INPUT_GRADIENT_TABLE_INVALID``, ``INPUT_FEW_DIRECTIONS``,
  ``INPUT_GRADIENT_NOT_UNIT``, ``INPUT_GRADIENT_ZERO_VECTOR``,
  ``INPUT_GRADIENTS_HALF_SPHERE`` - the gradient table of one series.
* ``INPUT_REVERSE_B0_ONLY`` - the reverse series holds only b=0 volumes (the
  ``-rpe_pair`` design); the paired mode cannot process it.
* ``INPUT_GRID_MISMATCH``, ``INPUT_PHASE_GRID_SHIFT`` - the two series are not
  on one voxel grid (slice count, orientation, position).
* ``INPUT_PHASE_ENCODING_NOT_OPPOSED``, ``INPUT_PHASE_LABEL_AXIS_MISMATCH``,
  ``INPUT_PHASE_ENCODING_POLARITY_UNKNOWN`` - JSON sidecar metadata.
* ``INPUT_FIELD_OF_VIEW_SMALL``, ``INPUT_VOXEL_ANISOTROPIC`` - coverage and
  resolution of the diffusion grid.
* ``INPUT_T1_NOT_3D``, ``INPUT_T1_RESOLUTION``, ``INPUT_T1_FIELD_OF_VIEW_SMALL``.
* ``INPUT_SUBJECT_ID_UNSAFE`` and the cohort findings ``COHORT_PROTOCOL_MIXED``,
  ``COHORT_SHELL_MODE_MIXED``, ``COHORT_SUBJECT_ID_COLLISION``.

``--aggregate-only`` prints counts and distributions without any subject
identifier or file name, for cohorts whose identifiers must not leave the
cluster.

Nothing is repaired and nothing is dropped: a finding names the subject, the
counts and the runs involved, and the caller decides.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import re
import struct
import sys
from typing import Any, Iterable, Sequence

FAIL = "FAIL"
WARNING = "WARNING"
INFO = "INFO"

GRID_ATOL_MM = 1e-5
GRID_RTOL = 1e-5
# float32 quaternion fields carry ~6e-8; writers differ by a few units of that.
QUATERNION_ATOL = 1e-6
# Largest |R^T R - I| of an sform that is still a rotation times voxel sizes (float32 rows).
SFORM_ORTHOGONALITY_ATOL = 1e-6
B0_THRESHOLD = 50.0
# Paired volumes are the same nominal b-value; scanners report it within a few s/mm2.
PAIR_MAX_BVALUE_DIFFERENCE = 100.0
PAIR_MIN_ABS_COSINE = 0.99

# Acquisition checks. A diffusion slab thinner than this cannot hold a whole adult brain.
MIN_DWI_FOV_MM = 110.0
MIN_T1_FOV_MM = 140.0
MAX_DWI_VOXEL_RATIO = 1.5
MAX_T1_VOXEL_MM = 1.5
MAX_T1_VOXEL_RATIO = 2.0
# Six directions define a tensor; 28 a spherical-harmonic fit of order 6.
MIN_DIRECTIONS_FAIL = 6
MIN_DIRECTIONS_WARN = 28
BVEC_NORM_TOLERANCE = 0.05
HALF_SPHERE_MEAN_NORM = 0.3
PHASE_GRID_ATOL_MM = 1e-3
SUBJECT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
PHASE_LABEL_AXES = {"AP": "AP", "PA": "AP", "LR": "LR", "RL": "LR", "IS": "SI", "SI": "SI"}

QFORM_CONSISTENT = "consistent"
QFORM_QUATERNION_PRECISION = "quaternion_precision"
QFORM_CONFLICT = "conflict"
QFORM_SINGLE = "single_transform"
QFORM_UNSUPPORTED = "unsupported_header"


class AuditError(ValueError):
    """An input could not be read well enough to audit it."""


def finding(code: str, severity: str, message: str, **details: Any) -> dict[str, Any]:
    return {"code": code, "severity": severity, "message": message, "details": details}


# --------------------------------------------------------------------------- NIfTI-1 header


def read_nifti_geometry(path: str) -> dict[str, Any]:
    """Dimensions and both coded transforms from a NIfTI-1 header (.nii / .nii.gz)."""

    opener = gzip.open if path.endswith(".gz") else open
    try:
        with opener(path, "rb") as handle:
            raw = handle.read(348)
    except (OSError, EOFError) as exc:
        raise AuditError(f"image header is unreadable: {type(exc).__name__}") from exc
    if len(raw) < 348:
        raise AuditError("image header is shorter than 348 bytes")
    for order in ("<", ">"):
        if struct.unpack(order + "i", raw[:4])[0] == 348:
            break
    else:
        return {"supported": False}
    dim = struct.unpack(order + "8h", raw[40:56])
    pixdim = struct.unpack(order + "8f", raw[76:108])
    qform_code, sform_code = struct.unpack(order + "2h", raw[252:256])
    quatern = struct.unpack(order + "3f", raw[256:268])
    qoffset = struct.unpack(order + "3f", raw[268:280])
    srow = [list(struct.unpack(order + "4f", raw[280 + 16 * i : 296 + 16 * i])) for i in range(3)]
    ndim = dim[0]
    if not 1 <= ndim <= 7:
        raise AuditError("image header has an invalid dimension count")
    shape = tuple(int(value) for value in dim[1 : 1 + ndim])
    return {
        "supported": True,
        "shape": shape,
        "volumes": int(shape[3]) if len(shape) >= 4 else 1,
        "pixdim": [float(value) for value in pixdim],
        "qform_code": int(qform_code),
        "sform_code": int(sform_code),
        "quatern": [float(value) for value in quatern],
        "qoffset": [float(value) for value in qoffset],
        "srow": [[float(value) for value in row] for row in srow],
    }


def _qform_matrix(
    quatern: Sequence[float], qoffset: Sequence[float], pixdim: Sequence[float], a_squared_shift: float = 0.0
) -> list[list[float]]:
    b, c, d = (float(value) for value in quatern)
    a = math.sqrt(max(0.0, 1.0 - (b * b + c * c + d * d) + a_squared_shift))
    rotation = [
        [a * a + b * b - c * c - d * d, 2 * b * c - 2 * a * d, 2 * b * d + 2 * a * c],
        [2 * b * c + 2 * a * d, a * a + c * c - b * b - d * d, 2 * c * d - 2 * a * b],
        [2 * b * d - 2 * a * c, 2 * c * d + 2 * a * b, a * a + d * d - c * c - b * b],
    ]
    qfac = -1.0 if pixdim[0] < 0 else 1.0
    scale = [float(pixdim[1]), float(pixdim[2]), float(pixdim[3]) * qfac]
    return [[rotation[i][j] * scale[j] for j in range(3)] + [float(qoffset[i])] for i in range(3)]


# The header stores b, c, d; a reader derives a = sqrt(1 - (b2 + c2 + d2)). Readers that sum in
# float32 (nibabel) and in double (niftilib) disagree on a by up to sqrt(~3e-7) when a is near 0.
_A_SQUARED_READER_SPREAD = 3.0e-7


def _determinant(m: Sequence[Sequence[float]]) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _rotation_quaternion(r: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Unit quaternion (a, b, c, d) with a >= 0 of a proper rotation matrix."""

    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = (0.25 * s, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s)
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2
        q = ((r[2][1] - r[1][2]) / s, 0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s)
    elif r[1][1] > r[2][2]:
        s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2
        q = ((r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s)
    else:
        s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2
        q = ((r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s)
    norm = math.sqrt(sum(value * value for value in q)) or 1.0
    q = tuple(value / norm for value in q)
    if q[0] < 0:
        q = tuple(-value for value in q)
    return q  # type: ignore[return-value]


def classify_qform_sform(
    *,
    sform: Sequence[Sequence[float]],
    sform_code: int,
    quatern: Sequence[float],
    qoffset: Sequence[float],
    pixdim: Sequence[float],
    qform_code: int,
    atol_mm: float = GRID_ATOL_MM,
    rtol: float = GRID_RTOL,
    quaternion_atol: float = QUATERNION_ATOL,
    qform_matrix: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Compare the coded transforms; rows are 3x4 (or 4x4) in the header's units.

    ``qform_matrix`` is the qform as the pipeline's reader computes it. Without
    it the matrix test covers the spread between readers, so ``consistent``
    means consistent for every reader.
    """

    if sform_code <= 0 or qform_code <= 0:
        return {"relation": QFORM_SINGLE, "max_abs_difference": None}
    s = [list(map(float, row[:4])) for row in sform[:3]]
    if qform_matrix is not None:
        candidates = [[list(map(float, row[:4])) for row in qform_matrix[:3]]]
    else:
        candidates = [
            _qform_matrix(quatern, qoffset, pixdim, shift)
            for shift in (0.0, _A_SQUARED_READER_SPREAD, -_A_SQUARED_READER_SPREAD)
        ]
    worst = max(abs(q[i][j] - s[i][j]) for q in candidates for i in range(3) for j in range(4))
    if all(
        abs(q[i][j] - s[i][j]) <= atol_mm + rtol * abs(s[i][j])
        for q in candidates for i in range(3) for j in range(4)
    ):
        return {"relation": QFORM_CONSISTENT, "max_abs_difference": worst}

    record: dict[str, Any] = {"relation": QFORM_CONFLICT, "max_abs_difference": worst}
    zooms = [math.sqrt(sum(s[i][j] ** 2 for i in range(3))) for j in range(3)]
    if min(zooms) <= 0:
        return record
    rotation = [[s[i][j] / zooms[j] for j in range(3)] for i in range(3)]
    # A quaternion cannot hold shear: a sheared sform and its qform are different transforms.
    shear = max(
        abs(sum(rotation[k][i] * rotation[k][j] for k in range(3)) - (1.0 if i == j else 0.0))
        for i in range(3) for j in range(3)
    )
    record["sform_non_orthogonality"] = shear
    if shear > SFORM_ORTHOGONALITY_ATOL:
        return record
    qfac = -1.0 if _determinant(rotation) < 0 else 1.0
    if qfac < 0:
        for i in range(3):
            rotation[i][2] = -rotation[i][2]
    a, b, c, d = _rotation_quaternion(rotation)
    stored = [float(value) for value in quatern]
    direct = max(abs(stored[0] - b), abs(stored[1] - c), abs(stored[2] - d))
    # q and -q are one rotation; near a == 0 a writer may store either sign.
    flipped = (
        max(abs(stored[0] + b), abs(stored[1] + c), abs(stored[2] + d))
        if a * a <= _A_SQUARED_READER_SPREAD
        else math.inf
    )
    # The matrix difference float32 rounding of b, c, d can cause: a is rebuilt from
    # 1 - (b2 + c2 + d2), so a reader may see a2 shifted by the spread in either direction.
    a_error = max(
        math.sqrt(a * a + _A_SQUARED_READER_SPREAD) - a,
        a - math.sqrt(max(0.0, a * a - _A_SQUARED_READER_SPREAD)),
    )
    explained = 4.0 * (a_error + 2.0 * quaternion_atol) * max(zooms) + atol_mm + rtol * max(
        abs(value) for row in s for value in row[:3]
    )
    stored_qfac = -1.0 if pixdim[0] < 0 else 1.0
    translation_ok = all(
        abs(float(qoffset[i]) - s[i][3]) <= atol_mm + rtol * abs(s[i][3]) for i in range(3)
    )
    zoom_ok = all(abs(float(pixdim[j + 1]) - zooms[j]) <= atol_mm + rtol * zooms[j] for j in range(3))
    record.update(
        {
            "quaternion_a": a,
            "quaternion_parameter_difference": min(direct, flipped),
            "translation_consistent": translation_ok,
            "voxel_size_consistent": zoom_ok,
            "rounding_explains_up_to": explained,
        }
    )
    linear_worst = max(abs(q[i][j] - s[i][j]) for q in candidates for i in range(3) for j in range(3))
    if (
        min(direct, flipped) <= quaternion_atol
        and translation_ok
        and zoom_ok
        and stored_qfac == qfac
        and linear_worst <= explained
    ):
        record["relation"] = QFORM_QUATERNION_PRECISION
    return record


def reader_qform(path: str) -> list[list[float]] | None:
    """The qform as nibabel (the pipeline's reader) computes it; None without nibabel."""

    try:
        import nibabel  # noqa: PLC0415 - optional: the audit must also run without it
    except Exception:  # noqa: BLE001
        return None
    try:
        matrix, code = nibabel.load(path).header.get_qform(coded=True)
    except Exception:  # noqa: BLE001
        return None
    if matrix is None or not code:
        return None
    return [[float(value) for value in row] for row in matrix[:3]]


def classify_header(geometry: dict[str, Any], **options: Any) -> dict[str, Any]:
    if not geometry.get("supported", False):
        return {"relation": QFORM_UNSUPPORTED, "max_abs_difference": None}
    return classify_qform_sform(
        sform=geometry["srow"],
        sform_code=geometry["sform_code"],
        quatern=geometry["quatern"],
        qoffset=geometry["qoffset"],
        pixdim=geometry["pixdim"],
        qform_code=geometry["qform_code"],
        **options,
    )


# --------------------------------------------------------------------------- gradient tables


def read_numbers(path: str) -> list[list[float]]:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            rows = [[float(token) for token in line.replace(",", " ").split()] for line in handle if line.strip()]
    except (OSError, ValueError) as exc:
        raise AuditError(f"gradient table is unreadable: {type(exc).__name__}") from exc
    return rows


def read_gradients(bval_path: str, bvec_path: str) -> tuple[list[float], list[tuple[float, float, float]]]:
    bvals = [value for row in read_numbers(bval_path) for value in row]
    rows = read_numbers(bvec_path)
    if len(rows) == 3 and len({len(row) for row in rows}) == 1:
        bvecs = list(zip(rows[0], rows[1], rows[2]))
    elif rows and all(len(row) == 3 for row in rows):
        bvecs = [tuple(row) for row in rows]
    else:
        raise AuditError("bvec table is neither 3xN nor Nx3")
    return bvals, bvecs  # type: ignore[return-value]


def _shell(value: float) -> int:
    return int(round(value / 100.0) * 100)


def same_weighting(first: float, second: float) -> bool:
    """Two b-values that can be one volume pair (no rounding boundary involved)."""
    return (first < B0_THRESHOLD) == (second < B0_THRESHOLD) and abs(first - second) <= PAIR_MAX_BVALUE_DIFFERENCE


def _run_inventory(base_dir: str, phase: str) -> dict[str, int | None]:
    """Volumes per un-merged run ``<phase>_<label>.bval`` next to the merged series."""

    runs: dict[str, int | None] = {}
    for path in sorted(glob.glob(os.path.join(glob.escape(base_dir), f"{phase}_*.bval"))):
        label = os.path.basename(path)[len(phase) + 1 : -len(".bval")]
        try:
            runs[label] = sum(len(row) for row in read_numbers(path))
        except AuditError:
            runs[label] = None
    return runs



# --------------------------------------------------------------------------- acquisition


def image_affine(geometry: dict[str, Any]) -> list[list[float]]:
    """Voxel-to-scanner rows the pipeline tools use: sform, else qform, else voxel sizes."""

    if geometry["sform_code"] > 0:
        return [list(row) for row in geometry["srow"]]
    pixdim = geometry["pixdim"]
    if geometry["qform_code"] > 0:
        return _qform_matrix(geometry["quatern"], geometry["qoffset"], pixdim)
    return [[float(pixdim[i + 1]) if i == j else 0.0 for j in range(3)] + [0.0] for i in range(3)]


def describe_grid(geometry: dict[str, Any]) -> dict[str, Any]:
    """Voxel size, anatomical axis codes, obliquity and extent of one image grid."""

    affine = image_affine(geometry)
    shape = list(geometry["shape"][:3])
    codes, voxel, obliquity = [], [], 0.0
    for j in range(3):
        column = [affine[i][j] for i in range(3)]
        norm = math.sqrt(sum(value * value for value in column))
        voxel.append(norm)
        if norm <= 0:
            codes.append("?")
            continue
        dominant = max(range(3), key=lambda i: abs(column[i]))
        codes.append(("RAS" if column[dominant] > 0 else "LPI")[dominant])
        obliquity = max(obliquity, math.degrees(math.acos(min(1.0, abs(column[dominant]) / norm))))
    return {
        "shape": shape,
        "voxel_mm": [round(value, 4) for value in voxel],
        "fov_mm": [round(shape[j] * voxel[j], 2) for j in range(3)],
        "orientation": "".join(codes),
        "obliquity_deg": round(obliquity, 3),
        "affine": affine,
    }


def audit_gradient_table(
    phase: str, bvals: Sequence[float], bvecs: Sequence[Sequence[float]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Findings that follow from one series' b-values and b-vectors alone."""

    findings: list[dict[str, Any]] = []
    record: dict[str, Any] = {}
    values = list(bvals) + [value for vector in bvecs for value in vector]
    if any(not math.isfinite(value) for value in values) or any(value < 0 for value in bvals):
        findings.append(
            finding("INPUT_GRADIENT_TABLE_INVALID", FAIL, f"{phase}: the gradient table holds a non-finite or negative value.", phase=phase)
        )
        return record, findings
    weighted = [(b, v) for b, v in zip(bvals, bvecs) if b >= B0_THRESHOLD]
    if len(weighted) == len(bvals) and bvals:
        findings.append(
            finding(
                "INPUT_NO_B0", FAIL,
                f"{phase}: no volume below b={B0_THRESHOLD:g}; distortion correction needs a b=0 volume in each series.",
                phase=phase, smallest_bvalue=min(bvals),
            )
        )
    norms = [math.sqrt(sum(x * x for x in v)) for _, v in weighted]
    zero = sum(norm == 0 for norm in norms)
    if zero:
        findings.append(
            finding("INPUT_GRADIENT_ZERO_VECTOR", WARNING, f"{phase}: {zero} diffusion-weighted volumes have a zero direction.", phase=phase, count=zero)
        )
    off_unit = sum(norm != 0 and abs(norm - 1.0) > BVEC_NORM_TOLERANCE for norm in norms)
    if off_unit:
        findings.append(
            finding(
                "INPUT_GRADIENT_NOT_UNIT", WARNING,
                f"{phase}: {off_unit} directions are not unit length; MRtrix scales the b-value by the squared length.",
                phase=phase, count=off_unit,
            )
        )
    per_shell: dict[int, set[tuple[int, int, int]]] = {}
    mean = [0.0, 0.0, 0.0]
    counted = 0
    for (b, v), norm in zip(weighted, norms):
        if norm == 0:
            continue
        unit = [x / norm for x in v]
        # +g and -g are one diffusion direction.
        sign = -1.0 if next((x for x in unit if abs(x) > 1e-6), 1.0) < 0 else 1.0
        per_shell.setdefault(_shell(b), set()).add(tuple(int(round(sign * x * 500)) for x in unit))  # type: ignore[arg-type]
        mean = [m + x for m, x in zip(mean, unit)]
        counted += 1
    record["directions_per_shell"] = {str(shell): len(items) for shell, items in sorted(per_shell.items())}
    # A protocol may carry a few low-b volumes as their own shell; only the whole table can be too small.
    total = len(set().union(*per_shell.values())) if per_shell else 0
    if per_shell and total < MIN_DIRECTIONS_FAIL:
        findings.append(
            finding(
                "INPUT_FEW_DIRECTIONS", FAIL,
                f"{phase}: {total} distinct diffusion directions in the whole series; fewer than six cannot define a diffusion tensor.",
                phase=phase, directions=total,
            )
        )
    else:
        for shell, items in sorted(per_shell.items()):
            if len(items) < MIN_DIRECTIONS_WARN:
                findings.append(
                    finding(
                        "INPUT_FEW_DIRECTIONS", WARNING,
                        f"{phase}: shell b={shell} has {len(items)} distinct directions; fewer than 28 limit the fibre model to a low order.",
                        phase=phase, shell=shell, directions=len(items),
                    )
                )
    if counted >= MIN_DIRECTIONS_FAIL:
        mean_norm = math.sqrt(sum((m / counted) ** 2 for m in mean))
        record["direction_mean_norm"] = round(mean_norm, 3)
        if mean_norm > HALF_SPHERE_MEAN_NORM:
            findings.append(
                finding(
                    "INPUT_GRADIENTS_HALF_SPHERE", INFO,
                    f"{phase}: the directions lie on one half of the sphere (mean vector length {mean_norm:.2f}); "
                    "eddy-current correction is less well conditioned than for a whole-sphere scheme. "
                    "Both eddy rules pass --slm=linear, which FSL recommends for such data.",
                    phase=phase, mean_norm=round(mean_norm, 3),
                )
            )
    return record, findings


def read_sidecar(path: str) -> dict[str, Any] | None:
    """Phase-encoding fields of a dcm2niix/BIDS JSON sidecar; None when absent or unreadable."""

    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    direction = data.get("PhaseEncodingDirection")
    axis = data.get("PhaseEncodingAxis")
    record: dict[str, Any] = {"axis": None, "polarity": None}
    if isinstance(direction, str) and direction[:1] in ("i", "j", "k"):
        record["axis"] = direction[0]
        record["polarity"] = "-" if direction.endswith("-") else "+"
    elif isinstance(axis, str) and axis[:1] in ("i", "j", "k"):
        record["axis"] = axis[0]
    readout = data.get("TotalReadoutTime")
    record["has_readout"] = isinstance(readout, (int, float)) and readout > 0
    # Sequence timing and scanner software: a change inside a cohort is a different protocol.
    acquisition = {}
    for key, digits in (("EchoTime", 4), ("RepetitionTime", 3), ("TotalReadoutTime", 4), ("MultibandAccelerationFactor", 0)):
        value = data.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            acquisition[key] = round(float(value), digits)
    for key in ("Manufacturer", "ManufacturersModelName", "SoftwareVersions"):
        if isinstance(data.get(key), str):
            acquisition[key] = data[key].strip()
    record["acquisition"] = acquisition
    return record


def audit_phase_encoding(
    phases: Sequence[str], sidecars: dict[str, dict[str, Any] | None], grids: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Compare the sidecars of the two series with each other and with the phase labels."""

    findings: list[dict[str, Any]] = []
    known = {phase: sidecars.get(phase) for phase in phases if sidecars.get(phase) and sidecars[phase]["axis"]}  # type: ignore[index]
    for phase, record in known.items():
        grid = grids.get(phase)
        expected = PHASE_LABEL_AXES.get(phase.upper())
        if grid and expected and "?" not in grid["orientation"]:
            code = grid["orientation"]["ijk".index(record["axis"])]  # type: ignore[index]
            anatomical = {"L": "LR", "R": "LR", "A": "AP", "P": "AP", "S": "SI", "I": "SI"}[code]
            if anatomical != expected:
                findings.append(
                    finding(
                        "INPUT_PHASE_LABEL_AXIS_MISMATCH", WARNING,
                        f"{phase}: the sidecar gives phase encoding along the {anatomical} axis, the series label says {expected}. "
                        "The label is what the distortion correction is told.",
                        phase=phase, sidecar_axis=anatomical, label_axis=expected,
                    )
                )
    if len(known) == 2:
        first, reverse = (known[phase] for phase in phases)
        if first["axis"] != reverse["axis"]:  # type: ignore[index]
            findings.append(
                finding(
                    "INPUT_PHASE_ENCODING_NOT_OPPOSED", FAIL,
                    f"{phases[0]} and {phases[1]} are phase-encoded along different image axes; they are not a reversed pair.",
                    axes={phases[0]: first["axis"], phases[1]: reverse["axis"]},  # type: ignore[index]
                )
            )
        elif first["polarity"] and reverse["polarity"]:  # type: ignore[index]
            if first["polarity"] == reverse["polarity"]:  # type: ignore[index]
                findings.append(
                    finding(
                        "INPUT_PHASE_ENCODING_NOT_OPPOSED", FAIL,
                        f"{phases[0]} and {phases[1]} have the same phase-encoding direction in their sidecars; "
                        "a reversed pair is needed to estimate the distortion field.",
                        direction=first["axis"] + ("-" if first["polarity"] == "-" else ""),  # type: ignore[index,operator]
                    )
                )
        else:
            findings.append(
                finding(
                    "INPUT_PHASE_ENCODING_POLARITY_UNKNOWN", INFO,
                    "the sidecars give the phase-encoding axis without its polarity; that the two series are reversed cannot be confirmed from metadata.",
                )
            )
    return findings


def audit_t1(path: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    findings: list[dict[str, Any]] = []
    try:
        geometry = read_nifti_geometry(path)
    except AuditError as exc:
        return {}, [finding("INPUT_PROVIDER_INVALID", FAIL, f"T1: {exc}.", phase="T1")]
    if not geometry.get("supported"):
        return {"volumes": None}, [finding("INPUT_HEADER_NOT_AUDITED", WARNING, "T1: not a NIfTI-1 header; not checked.", phase="T1")]
    if len(geometry["shape"]) < 3:
        return {}, [finding("INPUT_T1_NOT_3D", FAIL, "T1: fewer than three dimensions.", phase="T1")]
    grid = describe_grid(geometry)
    extra = [size for size in geometry["shape"][3:] if size > 1]
    record = {key: grid[key] for key in ("shape", "voxel_mm", "fov_mm", "orientation", "obliquity_deg")}
    if extra:
        findings.append(
            finding("INPUT_T1_NOT_3D", FAIL, f"T1: {extra[0]} volumes in one file; a single 3D volume is required.", phase="T1", volumes=extra[0])
        )
    voxel = grid["voxel_mm"]
    if min(voxel) > 0 and (max(voxel) > MAX_T1_VOXEL_MM or max(voxel) / min(voxel) > MAX_T1_VOXEL_RATIO):
        findings.append(
            finding(
                "INPUT_T1_RESOLUTION", WARNING,
                f"T1: voxel size {voxel} mm; thick or strongly anisotropic slices weaken brain extraction, tissue segmentation and registration.",
                phase="T1", voxel_mm=voxel,
            )
        )
    if min(grid["fov_mm"]) < MIN_T1_FOV_MM:
        findings.append(
            finding("INPUT_T1_FIELD_OF_VIEW_SMALL", WARNING, f"T1: extent {grid['fov_mm']} mm may not hold the whole head.", phase="T1", fov_mm=grid["fov_mm"])
        )
    relation = classify_header(geometry, qform_matrix=reader_qform(path))
    record["qform_sform"] = relation["relation"]
    if relation["relation"] == QFORM_CONFLICT:
        findings.append(
            finding(
                "INPUT_QFORM_SFORM_CONFLICT", WARNING,
                f"T1: coded qform and sform differ by up to {relation['max_abs_difference']:.3g}; tools that read different transforms place the image differently.",
                phase="T1", relation=relation["relation"],
            )
        )
    return record, findings


def find_t1(base_dir: str, name: str | None = None) -> str | None:
    """The T1 image in a subject's input directory; None unless exactly one candidate exists."""

    stems = [name] if name else ["T1", "T1w"]
    for stem in stems:
        for ext in (".nii.gz", ".nii"):
            path = os.path.join(base_dir, stem + ext)
            if os.path.isfile(path):
                return path
    if name:
        return None
    candidates = sorted(glob.glob(os.path.join(glob.escape(base_dir), "T1*.nii*")))
    return candidates[0] if len(candidates) == 1 else None


def protocol_signature(result: dict[str, Any], phases: Sequence[str]) -> str:
    """One line that is equal for subjects acquired with the same protocol."""

    parts = []
    for phase in phases:
        record = result["series"].get(phase, {})
        voxel = "x".join(f"{value:.2f}" for value in record.get("voxel_mm", [])) or "NA"
        shape = "x".join(str(value) for value in record.get("shape", [])) or "NA"
        shells = ",".join(str(value) for value in record.get("shells", [])) or "none"
        directions = ",".join(f"{k}:{v}" for k, v in sorted(record.get("directions_per_shell", {}).items())) or "none"
        timing = "; ".join(f"{key} {value}" for key, value in sorted((record.get("acquisition") or {}).items()))
        parts.append(
            f"{phase}[{shape} @ {voxel} mm {record.get('orientation', 'NA')}; volumes {record.get('gradient_count', 'NA')}; "
            f"b0 {record.get('b0_count', 'NA')}; shells {shells}; directions {directions}" + (f"; {timing}" if timing else "") + "]"
        )
    t1 = result.get("t1") or {}
    t1_voxel = "x".join(f"{value:.1f}" for value in t1.get("voxel_mm", [])) or "NA"
    parts.append(f"T1[{t1_voxel} mm]")
    return " ".join(parts)


def cohort_findings(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Findings about the cohort as a whole; they carry counts, never identifiers."""

    findings: list[dict[str, Any]] = []
    signatures: dict[str, int] = {}
    shell_modes: dict[str, int] = {}
    for result in results:
        signature = result.get("protocol")
        if signature:
            signatures[signature] = signatures.get(signature, 0) + 1
        shells = {shell for record in result["series"].values() for shell in record.get("shells", [])}
        if shells:
            mode = "multishell" if len(shells) > 1 else "single_shell"
            shell_modes[mode] = shell_modes.get(mode, 0) + 1
    if len(signatures) > 1:
        sizes = sorted(signatures.values(), reverse=True)
        findings.append(
            finding(
                "COHORT_PROTOCOL_MIXED", WARNING,
                f"{len(signatures)} acquisition protocols in one cohort (subjects per protocol: {sizes}); "
                "compare groups only within a protocol or model the protocol as a covariate.",
                protocols=len(signatures), subjects_per_protocol=sizes,
            )
        )
    if len(shell_modes) > 1:
        findings.append(
            finding(
                "COHORT_SHELL_MODE_MIXED", FAIL,
                f"single-shell and multishell subjects in one cohort ({shell_modes}); one run processes one shell mode.",
                **shell_modes,
            )
        )
    folded: dict[str, int] = {}
    for result in results:
        key = str(result["subject"]).lower()
        folded[key] = folded.get(key, 0) + 1
    collisions = sum(count > 1 for count in folded.values())
    if collisions:
        findings.append(
            finding(
                "COHORT_SUBJECT_ID_COLLISION", FAIL,
                f"{collisions} subject identifiers differ only in letter case or are repeated.", count=collisions,
            )
        )
    with_session = sum("_ses-" in str(result["subject"]) for result in results)
    if 0 < with_session < len(results):
        findings.append(
            finding(
                "COHORT_SESSION_SUFFIX_MIXED", WARNING,
                f"{with_session} of {len(results)} identifiers carry a session suffix (_ses-); the others do not.",
                with_session=with_session, total=len(results),
            )
        )
    if with_session:
        people = {str(result["subject"]).split("_ses-")[0] for result in results if "_ses-" in str(result["subject"])}
        if len(people) < with_session:
            findings.append(
                finding(
                    "COHORT_REPEATED_SESSIONS", INFO,
                    f"{with_session} sessions belong to {len(people)} subjects; sessions of one subject are not independent samples.",
                    sessions=with_session, subjects=len(people),
                )
            )
    return findings


# --------------------------------------------------------------------------- audit


def audit_phase_pair(
    *,
    subject: str,
    base_dir: str,
    phases: Sequence[str],
    rpe_mode: str = "all",
    qform_quaternion_precision: str = "error",
    t1_name: str | None = None,
    min_fov_mm: float = MIN_DWI_FOV_MM,
    files: dict[str, dict[str, str | None]] | None = None,
    t1_path: str | None = None,
) -> dict[str, Any]:
    """Audit ``<base_dir>/<phase>.{nii.gz,bval,bvec[,json]}`` for both phases, and the T1.

    ``files`` maps a phase to explicit ``image``/``bval``/``bvec``/``json`` paths for input
    layouts that do not use these names; ``t1_path`` does the same for the T1.
    """

    findings: list[dict[str, Any]] = []
    series: dict[str, dict[str, Any]] = {}
    grids: dict[str, dict[str, Any]] = {}
    sidecars: dict[str, dict[str, Any] | None] = {}
    if not SUBJECT_ID_PATTERN.match(str(subject)):
        findings.append(
            finding(
                "INPUT_SUBJECT_ID_UNSAFE", WARNING,
                "the subject identifier holds characters outside letters, digits, '.', '_' and '-'; "
                "scheduler variables and file templates may split or reject it.",
            )
        )
    for phase in phases:
        explicit = (files or {}).get(phase)
        record: dict[str, Any] = {"runs": {} if explicit is not None else _run_inventory(base_dir, phase)}
        if explicit is not None:
            image, bval, bvec = explicit.get("image"), explicit.get("bval") or "", explicit.get("bvec") or ""
            sidecar_path = explicit.get("json") or ""
        else:
            image = next(
                (os.path.join(base_dir, phase + ext) for ext in (".nii.gz", ".nii") if os.path.isfile(os.path.join(base_dir, phase + ext))),
                None,
            )
            bval, bvec = os.path.join(base_dir, phase + ".bval"), os.path.join(base_dir, phase + ".bvec")
            sidecar_path = os.path.join(base_dir, phase + ".json")
        missing = [name for name, path in (("image", image), ("bval", bval), ("bvec", bvec)) if not path or not os.path.isfile(path)]
        if missing:
            if record["runs"]:
                record["merged"] = False
            else:
                findings.append(finding("INPUT_MISSING", FAIL, f"{phase}: missing {', '.join(missing)}.", phase=phase, missing=missing))
            series[phase] = record
            continue
        record["merged"] = True
        try:
            geometry = read_nifti_geometry(image)  # type: ignore[arg-type]
            bvals, bvecs = read_gradients(bval, bvec)
        except AuditError as exc:
            findings.append(finding("INPUT_PROVIDER_INVALID", FAIL, f"{phase}: {exc}.", phase=phase))
            series[phase] = record
            continue
        record.update({"bvals": bvals, "bvecs": bvecs, "gradient_count": len(bvals), "b0_count": sum(v < B0_THRESHOLD for v in bvals)})
        record["shells"] = sorted({_shell(v) for v in bvals if v >= B0_THRESHOLD})
        table_record, table_findings = audit_gradient_table(phase, bvals, bvecs)
        record.update(table_record)
        findings.extend(table_findings)
        sidecars[phase] = read_sidecar(sidecar_path) if sidecar_path else None
        record["sidecar"] = "absent" if sidecars[phase] is None else ("phase_encoding" if sidecars[phase]["axis"] else "no_phase_encoding")
        if sidecars[phase] is not None:
            record["acquisition"] = sidecars[phase]["acquisition"]
        if geometry.get("supported"):
            record.update({"volumes": geometry["volumes"], "shape": list(geometry["shape"][:3])})
            if len(geometry["shape"]) >= 3:
                grid = grids[phase] = describe_grid(geometry)
                record.update({key: grid[key] for key in ("voxel_mm", "fov_mm", "orientation", "obliquity_deg")})
                if min(grid["fov_mm"]) < min_fov_mm:
                    findings.append(
                        finding(
                            "INPUT_FIELD_OF_VIEW_SMALL", WARNING,
                            f"{phase}: the imaged block is {grid['fov_mm']} mm; an extent under {min_fov_mm:g} mm cannot hold the whole brain, "
                            "so seed or target regions may lie partly outside it.",
                            phase=phase, fov_mm=grid["fov_mm"],
                        )
                    )
                if min(grid["voxel_mm"]) > 0 and max(grid["voxel_mm"]) / min(grid["voxel_mm"]) > MAX_DWI_VOXEL_RATIO:
                    findings.append(
                        finding(
                            "INPUT_VOXEL_ANISOTROPIC", WARNING,
                            f"{phase}: voxel size {grid['voxel_mm']} mm; strongly unequal voxel edges bias fibre orientation estimates.",
                            phase=phase, voxel_mm=grid["voxel_mm"],
                        )
                    )
            if not (geometry["volumes"] == len(bvals) == len(bvecs)):
                findings.append(
                    finding(
                        "INPUT_COUNT_MISMATCH", FAIL,
                        f"{phase}: image has {geometry['volumes']} volumes, bval {len(bvals)}, bvec {len(bvecs)}.",
                        phase=phase, volumes=geometry["volumes"], bval=len(bvals), bvec=len(bvecs),
                    )
                )
            if any(size % 2 for size in geometry["shape"][:3]):
                findings.append(
                    finding(
                        "INPUT_ODD_SPATIAL_AXIS", INFO,
                        f"{phase}: spatial shape {list(geometry['shape'][:3])} has an odd axis; dwifslpreproc pads it for topup.",
                        phase=phase, shape=list(geometry["shape"][:3]),
                    )
                )
            pipeline_qform = reader_qform(image)  # type: ignore[arg-type]
            relation = classify_header(geometry, qform_matrix=pipeline_qform)
            relation["reader"] = "nibabel" if pipeline_qform is not None else "none"
            record["qform_sform"] = relation
            if relation["relation"] in (QFORM_QUATERNION_PRECISION, QFORM_CONFLICT):
                precision = relation["relation"] == QFORM_QUATERNION_PRECISION
                accepted = precision and qform_quaternion_precision == "accept"
                # Without the pipeline's reader a precision-class header may or may not pass its matrix test.
                undecided = precision and pipeline_qform is None and not accepted
                if precision:
                    explanation = "; the qform is the float32-quaternion encoding of the same sform"
                    if accepted:
                        explanation += " (accepted by quality_control.qform_quaternion_precision)."
                    elif undecided:
                        explanation += ". Whether the grid policy rejects it depends on the reader; rerun with nibabel installed."
                    else:
                        explanation += ". The grid policy rejects it; every DWI-space product inherits this header."
                else:
                    explanation = "; the two transforms are different."
                findings.append(
                    finding(
                        "INPUT_QFORM_SFORM_CONFLICT",
                        INFO if accepted else (WARNING if undecided else FAIL),
                        f"{phase}: coded qform and sform differ by up to {relation['max_abs_difference']:.3g}" + explanation,
                        phase=phase, **relation,
                    )
                )
        else:
            record["volumes"] = None
            findings.append(finding("INPUT_HEADER_NOT_AUDITED", WARNING, f"{phase}: not a NIfTI-1 header; counts and transforms were not checked.", phase=phase))
        series[phase] = record

    first, reverse = (series.get(phases[0], {}), series.get(phases[1], {}))
    paired_mode = rpe_mode == "all"
    if len(grids) == 2:
        g_first, g_reverse = (grids[phase] for phase in phases)
        if g_first["shape"] != g_reverse["shape"] or g_first["orientation"] != g_reverse["orientation"]:
            findings.append(
                finding(
                    "INPUT_GRID_MISMATCH", FAIL,
                    f"{phases[0]} is {g_first['shape']} {g_first['orientation']} and {phases[1]} is {g_reverse['shape']} {g_reverse['orientation']}; "
                    "the two series cannot be concatenated on one voxel grid.",
                    shapes={phases[0]: g_first["shape"], phases[1]: g_reverse["shape"]},
                    orientations={phases[0]: g_first["orientation"], phases[1]: g_reverse["orientation"]},
                )
            )
        else:
            shift = max(abs(g_first["affine"][i][j] - g_reverse["affine"][i][j]) for i in range(3) for j in range(4))
            if shift > PHASE_GRID_ATOL_MM:
                findings.append(
                    finding(
                        "INPUT_PHASE_GRID_SHIFT", WARNING,
                        f"{phases[0]} and {phases[1]} have equal dimensions but their positions differ by up to {shift:.3g} "
                        "(mm or direction-cosine units); the slice block was re-prescribed between the two series.",
                        max_abs_difference=shift,
                    )
                )
    findings.extend(audit_phase_encoding(phases, sidecars, grids))
    if (
        paired_mode
        and "gradient_count" in first and "gradient_count" in reverse
        and reverse["gradient_count"] == reverse.get("b0_count")
        and first["gradient_count"] > first.get("b0_count", 0)
    ):
        findings.append(
            finding(
                "INPUT_REVERSE_B0_ONLY", FAIL,
                f"{phases[1]} holds only b=0 volumes ({reverse['gradient_count']}) while {phases[0]} holds the diffusion-weighted series "
                f"({first['gradient_count']} volumes). This is the reversed-b0 ('-rpe_pair') design; "
                "rpe_mode 'all' needs every volume in both directions.",
                counts={phases[0]: first["gradient_count"], phases[1]: reverse["gradient_count"]},
            )
        )
    if "gradient_count" in first and first["gradient_count"] == first.get("b0_count"):
        findings.append(
            finding(
                "INPUT_NO_DIFFUSION_WEIGHTING", FAIL,
                f"{phases[0]} holds {first['gradient_count']} volume(s) and none is diffusion-weighted; "
                "this is not a diffusion series (a reference or b=0 image was matched as the series).",
                counts={phase: series[phase].get("gradient_count") for phase in phases},
            )
        )
    t1_record: dict[str, Any] | None = None
    t1_path = t1_path or find_t1(base_dir, t1_name)
    if t1_path:
        t1_record, t1_findings = audit_t1(t1_path)
        findings.extend(t1_findings)
    if first.get("merged") and reverse.get("merged") and "gradient_count" in first and "gradient_count" in reverse:
        n_first, n_reverse = first["gradient_count"], reverse["gradient_count"]
        if n_first != n_reverse:
            total = n_first + n_reverse
            consequence = (
                "dwifslpreproc -rpe_all stops with 'input image must contain an even number of volumes'"
                if total % 2
                else "dwifslpreproc -rpe_all accepts the even total and assigns the wrong phase encoding "
                f"to {abs(n_first - n_reverse) // 2} volumes"
            )
            findings.append(
                finding(
                    "INPUT_PHASE_VOLUME_MISMATCH", FAIL if paired_mode else WARNING,
                    f"{phases[0]} has {n_first} volumes and {phases[1]} has {n_reverse}; {consequence}.",
                    counts={phases[0]: n_first, phases[1]: n_reverse},
                    runs={phase: series[phase]["runs"] for phase in phases},
                    unpaired_runs=_unpaired_runs(series, phases),
                )
            )
        else:
            bval_bad = [
                index for index, (x, y) in enumerate(zip(first["bvals"], reverse["bvals"]))
                if not same_weighting(x, y)
            ]
            cosine_bad = []
            for index, (u, v, bvalue) in enumerate(zip(first["bvecs"], reverse["bvecs"], first["bvals"])):
                if bvalue < B0_THRESHOLD:
                    continue
                nu, nv = math.sqrt(sum(x * x for x in u)), math.sqrt(sum(x * x for x in v))
                if nu == 0 or nv == 0:
                    continue  # a zero vector carries no direction to compare
                if abs(sum(x * y for x, y in zip(u, v))) / (nu * nv) < PAIR_MIN_ABS_COSINE:
                    cosine_bad.append(index)
            if bval_bad or cosine_bad:
                findings.append(
                    finding(
                        "INPUT_PHASE_GRADIENT_MISMATCH", FAIL if paired_mode else WARNING,
                        f"{phases[0]} and {phases[1]} have {n_first} volumes each but are not volume-wise pairs: "
                        f"{len(bval_bad)} differ in shell, {len(cosine_bad)} in direction.",
                        shell_mismatches=len(bval_bad), direction_mismatches=len(cosine_bad),
                        first_index=min(bval_bad + cosine_bad),
                    )
                )
    elif any(record.get("merged") is False for record in (first, reverse)):
        unpaired = _unpaired_runs(series, phases)
        if unpaired:
            findings.append(
                finding(
                    "INPUT_PHASE_VOLUME_MISMATCH", FAIL if paired_mode else WARNING,
                    f"un-merged runs do not pair between {phases[0]} and {phases[1]}: {', '.join(unpaired)}.",
                    runs={phase: series[phase]["runs"] for phase in phases}, unpaired_runs=unpaired,
                )
            )

    for record in series.values():
        record.pop("bvals", None)
        record.pop("bvecs", None)
    worst = FAIL if any(item["severity"] == FAIL for item in findings) else (
        WARNING if any(item["severity"] == WARNING for item in findings) else "PASS"
    )
    result = {"subject": subject, "verdict": worst, "series": series, "t1": t1_record, "findings": findings}
    result["protocol"] = protocol_signature(result, phases)
    return result


def _unpaired_runs(series: dict[str, dict[str, Any]], phases: Sequence[str]) -> list[str]:
    first, reverse = (series.get(phase, {}).get("runs", {}) for phase in phases)
    notes = []
    for label in sorted(set(first) | set(reverse)):
        if first.get(label) != reverse.get(label):
            notes.append(f"{label}: {phases[0]}={first.get(label, 'absent')} {phases[1]}={reverse.get(label, 'absent')}")
    return notes


def audit_cohort(
    input_dir: str,
    subjects: Iterable[str],
    *,
    phases: Sequence[str],
    stage_dir: str = "base",
    rpe_mode: str = "all",
    qform_quaternion_precision: str = "error",
    t1_name: str | None = None,
    min_fov_mm: float = MIN_DWI_FOV_MM,
) -> list[dict[str, Any]]:
    results = []
    for subject in subjects:
        base = os.path.join(input_dir, subject, stage_dir) if stage_dir else os.path.join(input_dir, subject)
        if not os.path.isdir(base):
            results.append(
                {"subject": subject, "verdict": FAIL, "series": {}, "t1": None, "protocol": None,
                 "findings": [finding("INPUT_MISSING", FAIL, "subject input directory not found.")]}
            )
            continue
        results.append(
            audit_phase_pair(
                subject=subject, base_dir=base, phases=phases, rpe_mode=rpe_mode,
                qform_quaternion_precision=qform_quaternion_precision,
                t1_name=t1_name, min_fov_mm=min_fov_mm,
            )
        )
    return results


def format_tsv(results: Sequence[dict[str, Any]], phases: Sequence[str]) -> str:
    lines = ["subject\tverdict\t" + "\t".join(f"{phase}_volumes" for phase in phases) + "\tqform_sform\tcodes\tdetail"]
    for result in results:
        counts = [str(result["series"].get(phase, {}).get("gradient_count", "NA")) for phase in phases]
        relations = sorted(
            {record.get("qform_sform", {}).get("relation", "NA") for record in result["series"].values()} or {"NA"}
        )
        blocking = [item for item in result["findings"] if item["severity"] != INFO]
        codes = ",".join(sorted({item["code"] for item in blocking})) or "-"
        detail = " | ".join(item["message"] for item in blocking) or "-"
        lines.append("\t".join([result["subject"], result["verdict"], *counts, "/".join(relations), codes, detail]))
    return "\n".join(lines) + "\n"


def summarise(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_code: dict[str, list[str]] = {}
    for result in results:
        for item in result["findings"]:
            if item["severity"] == FAIL:
                by_code.setdefault(item["code"], []).append(result["subject"])
    cohort = cohort_findings(results)
    return {
        "subjects": len(results),
        "pass": sum(result["verdict"] == "PASS" for result in results),
        "warning": sum(result["verdict"] == WARNING for result in results),
        "fail": sum(result["verdict"] == FAIL for result in results),
        "fail_subjects_by_code": {code: sorted(set(names)) for code, names in sorted(by_code.items())},
        "cohort_findings": cohort,
        "cohort_fail": sum(item["severity"] == FAIL for item in cohort),
    }


def _distribution(values: Sequence[float]) -> dict[str, Any] | None:
    ordered = sorted(values)
    if not ordered:
        return None
    return {"n": len(ordered), "min": ordered[0], "median": ordered[len(ordered) // 2], "max": ordered[-1]}


def aggregate(results: Sequence[dict[str, Any]], phases: Sequence[str]) -> dict[str, Any]:
    """Cohort counts and distributions with no subject identifier and no file name."""

    subjects_by_code: dict[str, dict[str, int]] = {}
    for result in results:
        seen: set[tuple[str, str]] = set()
        for item in result["findings"]:
            seen.add((item["code"], item["severity"]))
        for code, severity in seen:
            subjects_by_code.setdefault(code, {}).setdefault(severity, 0)
            subjects_by_code[code][severity] += 1
    protocols: dict[str, int] = {}
    for result in results:
        if result.get("protocol"):
            protocols[result["protocol"]] = protocols.get(result["protocol"], 0) + 1
    per_phase: dict[str, Any] = {}
    for phase in phases:
        records = [result["series"].get(phase, {}) for result in results]
        counts: dict[str, int] = {}
        for record in records:
            for key in ("orientation", "sidecar"):
                label = f"{key}={record.get(key, 'NA')}"
                counts[label] = counts.get(label, 0) + 1
            relation = (record.get("qform_sform") or {}).get("relation", "NA")
            counts[f"qform_sform={relation}"] = counts.get(f"qform_sform={relation}", 0) + 1
        header_classes: dict[str, list[float]] = {}
        conflicts = []
        for record in records:
            relation = record.get("qform_sform") or {}
            if relation.get("max_abs_difference") is not None:
                header_classes.setdefault(relation["relation"], []).append(relation["max_abs_difference"])
            if relation.get("relation") == QFORM_CONFLICT:
                conflicts.append({key: value for key, value in relation.items() if key != "reader"})
        per_phase[phase] = {
            "volumes": _distribution([record["gradient_count"] for record in records if "gradient_count" in record]),
            "b0": _distribution([record["b0_count"] for record in records if "b0_count" in record]),
            "obliquity_deg": _distribution([record["obliquity_deg"] for record in records if "obliquity_deg" in record]),
            "smallest_extent_mm": _distribution([min(record["fov_mm"]) for record in records if "fov_mm" in record]),
            "largest_voxel_mm": _distribution([max(record["voxel_mm"]) for record in records if "voxel_mm" in record]),
            "counts": dict(sorted(counts.items())),
            "qform_sform_difference": {name: _distribution(values) for name, values in sorted(header_classes.items())},
            "qform_sform_conflicts": conflicts,
        }
    t1_records = [result["t1"] for result in results if result.get("t1")]
    cohort = cohort_findings(results)
    return {
        "schema_version": "neurosnake.input-audit-aggregate.v1",
        "subjects": len(results),
        "verdicts": {
            "pass": sum(result["verdict"] == "PASS" for result in results),
            "warning": sum(result["verdict"] == WARNING for result in results),
            "fail": sum(result["verdict"] == FAIL for result in results),
        },
        "subjects_by_code_and_severity": dict(sorted(subjects_by_code.items())),
        "protocols": [
            {"subjects": count, "protocol": signature}
            for signature, count in sorted(protocols.items(), key=lambda item: (-item[1], item[0]))
        ],
        "series": per_phase,
        "t1": {
            "found": len(t1_records),
            "largest_voxel_mm": _distribution([max(record["voxel_mm"]) for record in t1_records if record.get("voxel_mm")]),
            "smallest_extent_mm": _distribution([min(record["fov_mm"]) for record in t1_records if record.get("fov_mm")]),
        },
        "cohort_findings": [{"code": item["code"], "severity": item["severity"], "details": item["details"]} for item in cohort],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--subjects", nargs="*", default=[], help="subject ids; omit with --all")
    parser.add_argument("--all", action="store_true", help="audit every subject directory under --input-dir")
    parser.add_argument("--phase-pair", nargs=2, default=["LR", "RL"], metavar=("FIRST", "REVERSE"))
    parser.add_argument("--stage-dir", default="base")
    parser.add_argument("--rpe-mode", default="all")
    parser.add_argument("--qform-quaternion-precision", choices=["error", "accept"], default="error")
    parser.add_argument("--tsv", help="write the per-subject table here")
    parser.add_argument("--json", help="write full findings here")
    parser.add_argument("--report-only", action="store_true", help="exit 0 even when a subject fails")
    parser.add_argument("--quiet", action="store_true", help="print the summary only")
    parser.add_argument("--t1-name", help="stem of the T1 image in the subject directory; default: T1, T1w or a single T1* file")
    parser.add_argument("--min-fov-mm", type=float, default=MIN_DWI_FOV_MM, help="smallest diffusion extent that is not reported")
    parser.add_argument(
        "--aggregate-only", action="store_true",
        help="print and write cohort counts only: no subject identifier and no file name leaves this process",
    )
    args = parser.parse_args(argv)
    if args.aggregate_only and args.tsv:
        parser.error("--aggregate-only writes no per-subject table; drop --tsv")

    subjects = [item for token in args.subjects for item in re.split(r"[,\s]+", token) if item]
    if args.all:
        subjects = sorted(
            name for name in os.listdir(args.input_dir)
            if os.path.isdir(os.path.join(args.input_dir, name)) and not name.startswith(".")
        )
    if not subjects:
        parser.error("no subjects: pass --subjects or --all")
    results = audit_cohort(
        args.input_dir, subjects, phases=args.phase_pair, stage_dir=args.stage_dir,
        rpe_mode=args.rpe_mode, qform_quaternion_precision=args.qform_quaternion_precision,
        t1_name=args.t1_name, min_fov_mm=args.min_fov_mm,
    )
    if args.aggregate_only:
        report = aggregate(results, args.phase_pair)
        if args.json:
            with open(args.json, "w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=1, sort_keys=True)
        print("INPUT_AUDIT_AGGREGATE=" + json.dumps(report, sort_keys=True))
        failed = report["verdicts"]["fail"] or any(item["severity"] == FAIL for item in report["cohort_findings"])
        return 0 if args.report_only or not failed else 3
    table = format_tsv(results, args.phase_pair)
    if args.tsv:
        with open(args.tsv, "w", encoding="utf-8") as handle:
            handle.write(table)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump({"summary": summarise(results), "results": results}, handle, indent=1)
    if not args.quiet:
        sys.stdout.write(table)
    summary = summarise(results)
    print("INPUT_AUDIT_SUMMARY=" + json.dumps(summary, sort_keys=True))
    for item in summary["cohort_findings"]:
        print(f"INPUT_AUDIT_COHORT {item['severity']} {item['code']}: {item['message']}")
    return 0 if args.report_only or (summary["fail"] == 0 and summary["cohort_fail"] == 0) else 3


if __name__ == "__main__":
    raise SystemExit(main())

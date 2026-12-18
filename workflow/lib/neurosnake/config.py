"""Strict whole-configuration model and deterministic overlay resolution."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    ValidationError,
    field_validator,
    model_validator,
)

from .errors import ConfigError


RUN_SPEC_SCHEMA_VERSION = "1.0.0"
STAGE_SELECTOR_DEPRECATED = (
    "config key 'enabled_rules' is deprecated; use 'enabled_stages'"
)

Hemisphere = Literal["left", "right"]
RegistrationBackend = Literal["ants", "fsl", "fs"]
Engine = Literal["fsl", "mrtrix"]
TractographyMode = Literal["competitive", "independent"]
TargetType = Literal["single", "composite"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class CustomInputLayout(StrictModel):
    subject_dir: str = "{subject}/base"
    ap_stem: str = "AP"
    pa_stem: str = "PA"
    lr_stem: str = "LR"
    rl_stem: str = "RL"
    t1_stem: str = "T1"


class BidsEntityQuery(StrictModel):
    """Entity filters which must identify exactly one BIDS image."""

    session: str = ""
    acquisition: str = ""
    run: str | int | None = None
    reconstruction: str = ""
    echo: str | int | None = None
    part: str = ""
    direction: str = ""


class BidsInputLayout(StrictModel):
    """Optional PyBIDS-backed input provider.

    Datatype and suffix are fixed by the requested role (DWI or T1w).  The
    remaining entities refine the query; glob patterns are deliberately not a
    public input-selection mechanism.
    """

    session: str = ""
    database_path: str = ""
    validate_dataset: bool = Field(default=True, alias="validate")
    ap: BidsEntityQuery = Field(default_factory=lambda: BidsEntityQuery(direction="AP"))
    pa: BidsEntityQuery = Field(default_factory=lambda: BidsEntityQuery(direction="PA"))
    lr: BidsEntityQuery = Field(default_factory=lambda: BidsEntityQuery(direction="LR"))
    rl: BidsEntityQuery = Field(default_factory=lambda: BidsEntityQuery(direction="RL"))
    t1: BidsEntityQuery = Field(default_factory=BidsEntityQuery)


class InputLayout(StrictModel):
    mode: Literal["custom", "bids"] = "custom"
    custom: CustomInputLayout = Field(default_factory=CustomInputLayout)
    bids: BidsInputLayout = Field(default_factory=BidsInputLayout)


class HcpPreprocessedInput(StrictModel):
    staged_dir: str = "hcp_preprocessed"
    data: str = "data.nii.gz"
    bvals: str = "bvals"
    bvecs: str = "bvecs"
    brain_mask: str = "nodif_brain_mask.nii.gz"
    manifest: str = "import_manifest.json"
    bedpostx: str = "hcp_bedpostx"
    reuse_bedpostx: bool = False


class RawInputProvenance(StrictModel):
    source: str = "raw diffusion input"
    source_uri: str = ""
    coordinate_space: str = "acquisition_native_DWI"
    gradient_geometry_correction: str = "not_recorded"
    gradient_deviation_modeling: str = "not_recorded"


class InputData(StrictModel):
    processing_level: Literal["raw", "hcp_preprocessed"] = "raw"
    hcp_preprocessed: HcpPreprocessedInput = Field(default_factory=HcpPreprocessedInput)
    raw: RawInputProvenance = Field(default_factory=RawInputProvenance)


class DwiPreprocessing(StrictModel):
    phase_pair: tuple[
        Literal["AP", "PA", "LR", "RL"], Literal["AP", "PA", "LR", "RL"]
    ] = ("AP", "PA")
    rpe_mode: Literal["all", "split"] = "all"
    hcp_pipeline: str = ""
    total_readout_time: float | None = Field(default=None, gt=0)
    eddy_mem_mb: int | None = Field(default=None, gt=0)
    eddy_runtime_min: int | None = Field(default=None, gt=0)
    eddy_gpu_slots: int = Field(default=0, ge=0, le=1)
    eddy_initrand: bool = True

    @model_validator(mode="after")
    def validate_phase_pair(self) -> "DwiPreprocessing":
        if self.phase_pair not in {
            ("AP", "PA"),
            ("PA", "AP"),
            ("LR", "RL"),
            ("RL", "LR"),
        }:
            raise ValueError("phase_pair must be AP/PA, PA/AP, LR/RL, or RL/LR")
        return self


class BidsDerivatives(StrictModel):
    name: str = "neurosnake"
    desc: str = "preproc"
    dataset_name: str = "NeuroSnake derivatives"
    root: str = ""
    session: str = ""
    prefer_debiased_t1: bool = False


class OutputLayout(StrictModel):
    mode: Literal["custom", "bids_derivatives", "both"] = "custom"
    bids_derivatives: BidsDerivatives = Field(default_factory=BidsDerivatives)


class AtroposCsfSelection(StrictModel):
    # interior_csf: all selected CSF inside the one-voxel-eroded brain mask.
    # largest_component: only its largest connected piece (the rule before 1.0.0).
    ventricle_mask: Literal["interior_csf", "largest_component"] = "interior_csf"
    posterior_threshold: float = Field(default=0.55, gt=0, lt=1)
    intensity_tie_fraction: float = Field(default=0.03, ge=0)
    warn_min_intensity_separation_fraction: float = Field(default=0.05, ge=0)
    warn_min_csf_fraction: float = Field(default=0.005, ge=0, le=1)
    warn_max_csf_fraction: float = Field(default=0.50, ge=0, le=1)
    warn_max_component_fraction: float = Field(default=0.20, gt=0, le=1)
    fail_min_class_voxels: int = Field(default=32, gt=0)
    fail_min_ventricle_voxels: int = Field(default=8, gt=0)
    fail_min_spatial_score_margin: float = Field(default=0.02, ge=0)

    @model_validator(mode="after")
    def validate_csf_fractions(self) -> "AtroposCsfSelection":
        if self.warn_min_csf_fraction >= self.warn_max_csf_fraction:
            raise ValueError(
                "warn_min_csf_fraction must be less than warn_max_csf_fraction"
            )
        return self


class DwiBrainMaskMap(StrictModel):
    default: Literal["fsl", "ants", "synthstrip"] | None = None
    bedpostx: Literal["fsl", "ants", "synthstrip"] | None = None
    fsl_tractography: Literal["fsl", "ants", "synthstrip"] | None = None
    quant: Literal["fsl", "ants", "synthstrip"] | None = None


class PipelineSettings(StrictModel):
    subjects: list[str | int] | None = None
    compartments: list[str]
    hemispheres: list[Hemisphere] = Field(default_factory=lambda: ["left", "right"])
    t1_brain_extraction: Literal["ants", "synthstrip", "fsl", "provided"] = "ants"
    # Read only with t1_brain_extraction "provided": an existing binary brain
    # mask on the input T1 grid (the demo phantom knows its brain exactly).
    t1_brain_mask: str | None = None
    synthstrip_opts: str = ""
    dwi_brain_mask: Literal["fsl", "ants", "synthstrip"] | DwiBrainMaskMap = Field(
        default_factory=lambda: DwiBrainMaskMap(
            bedpostx="ants", fsl_tractography="fsl", quant="fsl"
        )
    )
    synthstrip_validation_relpaths: list[str] = Field(default_factory=list)
    fsl_brain_extraction: Literal["ants", "fsl"] = "fsl"
    atropos_csf_selection: AtroposCsfSelection = Field(
        default_factory=AtroposCsfSelection
    )

    @field_validator("compartments", "hemispheres")
    @classmethod
    def nonempty_unique(cls, value: list[Any]) -> list[Any]:
        if not value:
            raise ValueError("must not be empty")
        if len(value) != len(set(str(item) for item in value)):
            raise ValueError("must not contain duplicate values")
        return value

    @model_validator(mode="after")
    def t1_brain_mask_matches_extraction(self) -> "PipelineSettings":
        has_path = bool(self.t1_brain_mask and str(self.t1_brain_mask).strip())
        if self.t1_brain_extraction == "provided" and not has_path:
            raise ValueError(
                "t1_brain_extraction 'provided' requires pipeline_settings.t1_brain_mask"
            )
        if has_path and not Path(str(self.t1_brain_mask)).expanduser().is_absolute():
            raise ValueError("t1_brain_mask must be an absolute path")
        if self.t1_brain_extraction != "provided" and self.t1_brain_mask is not None:
            raise ValueError(
                "t1_brain_mask is read only with t1_brain_extraction 'provided'"
            )
        return self


class RuntimeSettings(StrictModel):
    mode: Literal["local", "cluster"] = "local"
    mark_done: bool = False
    mark_done_until: str = ""
    seed_output_dir: str = ""
    touch_then_run: bool = False

    @model_validator(mode="after")
    def validate_modes(self) -> "RuntimeSettings":
        if self.mark_done and self.touch_then_run:
            raise ValueError("mark_done and touch_then_run are mutually exclusive")
        return self


class SingularitySettings(StrictModel):
    enabled: bool = True
    runtime: Literal["singularity", "apptainer"] = "singularity"
    fsl: str = ""
    mrtrix: str = ""
    ants: str = ""
    synthstrip: str = ""
    freesurfer: str = ""
    synthmorph: str = ""
    freesurfer_fsl_ants: str = ""
    bash_python: str = ""
    mrtrix_ants: str = ""
    fs_license: str = ""
    env_file_setter: str = ""


class ResourceSpec(StrictModel):
    threads: int = Field(gt=0)
    mem_mb: int = Field(gt=0)
    runtime: int = Field(gt=0)
    gpu: int | None = Field(default=None, ge=0)


class ResourceLimits(StrictModel):
    gpu_slots: int = Field(default=1, ge=0)
    heavy_slots: int = Field(default=4, ge=0)
    medium_slots: int = Field(default=8, ge=0)
    light_slots: int = Field(default=999, ge=0)


class Resources(StrictModel):
    default: ResourceSpec | None = None
    light: ResourceSpec | None = None
    medium: ResourceSpec | None = None
    heavy: ResourceSpec | None = None
    gpu: ResourceSpec | None = None
    limits: ResourceLimits = Field(default_factory=ResourceLimits)
    rules: dict[str, ResourceSpec] = Field(default_factory=dict)


class PathSpec(StrictModel):
    path: str


class SeedMask(PathSpec):
    name: str


class HemisphereMasks(StrictModel):
    seed_mask: SeedMask
    target_mask_dir: dict[str, PathSpec]


class Masks(StrictModel):
    path: str = ""
    exclusion_mask_dir: PathSpec = Field(default_factory=lambda: PathSpec(path=""))
    left: HemisphereMasks
    right: HemisphereMasks


class MidlineExclusion(StrictModel):
    source: Literal["auto", "generated", "existing", "supplied_dwi"] = "auto"
    generated_with: Literal["fsl", "mrtrix"] = "fsl"
    path: str | None = None
    name: str = "midline_plane.MNI"
    include_other_exclusions: bool = True


class MidlineMask(StrictModel):
    half_width_voxels: int = Field(default=2, gt=0)


class MaskRegistrationFs(StrictModel):
    model: Literal["affine", "rigid", "deform", "joint"] = "affine"
    t1_to_dwi_backend: Literal["fsl", "fs", "ants"] = "fsl"
    t1_to_dwi_fs_mode: Literal["rigid", "affine"] = "rigid"


class ProbtrackxPost(StrictModel):
    wta_min_ratio: float = Field(default=0.05, ge=0, le=1)
    wta_eq_tolerance: float = Field(default=1e-12, ge=0)
    single_map_max_fraction: float = Field(default=0.05, ge=0, le=1)


class ProbtrackxFsl(StrictModel):
    mode: TractographyMode = "competitive"
    mask_alg: RegistrationBackend = "ants"
    hcp_pipeline: str | None = None
    post: ProbtrackxPost = Field(default_factory=ProbtrackxPost)


class MrtrixTractography(StrictModel):
    mode: TractographyMode = "competitive"
    wta_min_ratio: float = Field(default=0.05, ge=0, le=1)
    wta_eq_tolerance: float = Field(default=1e-12, ge=0)


class TckgenSettings(StrictModel):
    profile: Literal["legacy_act", "p3_native_union_stop"] = "legacy_act"
    algorithm: str = "iFOD2"
    spv: int = Field(default=3000, gt=0)
    spv_single_target: int | None = Field(default=None, gt=0)
    spv_composite: int | None = Field(default=None, gt=0)
    step: float = Field(default=0.75, gt=0)
    angle: float = Field(default=45, gt=0, le=180)
    minlength: float = Field(default=10, ge=0)
    maxlength: float = Field(default=250, gt=0)
    cutoff: float = Field(default=0.06, ge=0)
    threads: int | None = Field(default=None, gt=0)
    backtrack: bool = False
    crop_at_gmwmi: bool = False
    ends_only: bool = False
    seeds: int | None = Field(default=None, gt=0)
    select: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_lengths(self) -> "TckgenSettings":
        if self.minlength >= self.maxlength:
            raise ValueError("minlength must be less than maxlength")
        return self


class TensorFit(StrictModel):
    max_bval: float | None = Field(default=1000, gt=0)


class WtaEngine(StrictModel):
    enabled: bool = True
    mask_algs: list[RegistrationBackend]
    target_types: list[TargetType]
    modes: list[TractographyMode] = Field(default_factory=lambda: ["competitive"])


class WtaEngines(StrictModel):
    fsl: WtaEngine | bool | None = None
    mrtrix: WtaEngine | bool | None = None


class MrtrixTraversal(StrictModel):
    """Opt-in MRtrix traversal route; a sibling of ``engines``, not an engine.

    It never uses or relaxes the frozen ``p3_native_union_stop`` checks.
    """

    enabled: bool = True
    mask_algs: list[RegistrationBackend] = Field(min_length=1)
    starts_per_voxel: int = Field(default=5000, gt=0)
    threads: int = Field(default=4, gt=0)
    campaign: str = Field(
        default="neurosnake-mrtrix-traversal-v1",
        pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$",
    )
    expected_mrtrix_commit: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{40}$"
    )
    # Interpreter for the cell and post-analysis scripts; None uses the
    # Snakemake interpreter. It must have numpy, nibabel and the neurosnake lib.
    python: str | None = Field(default=None, min_length=1)

    @field_validator("mask_algs")
    @classmethod
    def unique_mask_algs(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("mask_algs must not repeat a registration backend")
        return value


class WtaTractography(StrictModel):
    engines: WtaEngines
    mrtrix_traversal: MrtrixTraversal | None = None


class TargetDiscovery(StrictModel):
    source: Literal["mask_directory"] = "mask_directory"
    extensions: list[str] = Field(default_factory=lambda: [".nii.gz"])
    id_from: Literal["basename"] = "basename"
    ordering: Literal["sorted"] = "sorted"
    hemisphere_suffix: Literal["auto"] = "auto"
    aliases: dict[str, str] = Field(default_factory=dict)


class AssignmentSettings(StrictModel):
    method: Literal["argmax"] = "argmax"
    minimum_total_connectivity: float = Field(default=0, ge=0)
    minimum_dominant_probability: float | None = Field(default=None, ge=0, le=1)
    minimum_margin: float | None = Field(default=None, ge=0, le=1)
    tie_tolerance: float = Field(default=1e-7, ge=0)
    tie_policy: Literal["unassigned"] = "unassigned"


class ConnectivityParcellation(StrictModel):
    enabled: bool = False
    level: Literal["target", "compartment"] = "target"
    target_discovery: TargetDiscovery = Field(default_factory=TargetDiscovery)
    normalization: Literal["within_voxel_sum"] = "within_voxel_sum"
    assignment: AssignmentSettings = Field(default_factory=AssignmentSettings)


class QuantFeature(StrictModel):
    enabled: bool = False
    engines: list[Engine] = Field(default_factory=list)


class ClassificationFeature(QuantFeature):
    threshold_mode: Literal["absolute", "sd"] = "absolute"
    absolute_threshold: float | None = Field(default=None, ge=0, le=1)
    sd_above_mean: float | None = Field(default=None, ge=0)
    min_probability_floor: float = Field(default=0.55, ge=0, le=1)


class EqualVolume(StrictModel):
    mode: Literal["fixed"] = "fixed"
    target_voxels: int = Field(gt=0)
    tie_tolerance: int = Field(default=0, ge=0)


class EqualVolumeFeature(QuantFeature):
    min_probability_floor: float = Field(default=0.55, ge=0, le=1)
    volume: EqualVolume


class MicrostructureFeature(QuantFeature):
    tensor_backend: Engine = "mrtrix"


class ReverseTractFeature(QuantFeature):
    bait_subtract: bool = True


class RatioQcFeature(QuantFeature):
    source: Literal["wta", "tail"] = "wta"
    striosome_fraction: float = Field(default=0.15, ge=0, le=1)
    matrix_fraction: float = Field(default=0.85, ge=0, le=1)
    tolerance: float = Field(default=0.1, ge=0, le=1)


class CompartmentQuant(StrictModel):
    classification: ClassificationFeature | None = None
    equal_volume_masks: EqualVolumeFeature | None = None
    microstructure: MicrostructureFeature | None = None
    reverse_tract: ReverseTractFeature | None = None
    ratio_qc: RatioQcFeature | None = None


class ThalamicReconstruction(StrictModel):
    mode: Literal["run", "existing"] = "run"
    subjects_dir: str = ""
    subject_template: str = "{subject}"


class ThalamicNucleiReference(StrictModel):
    enabled: bool = False
    implementation: Literal["freesurfer_t1"] = "freesurfer_t1"
    atlas_version: str = "v13"
    reconstruction: ThalamicReconstruction = Field(
        default_factory=ThalamicReconstruction
    )
    write_posteriors: bool = False
    comparison_space: Literal["t1"] = "t1"
    use_as_seed: bool = False


class ThalamicConvergence(StrictModel):
    enabled: bool = False
    mapping_file: str = ""
    engines: list[Engine] = Field(default_factory=lambda: ["fsl", "mrtrix"])
    registration_backends: list[RegistrationBackend] = Field(
        default_factory=lambda: ["ants", "fsl", "fs"]
    )
    mode: Literal["competitive"] = "competitive"
    minimum_nucleus_voxels: int = Field(default=10, gt=0)
    create_reduced_bundle: bool = True


class ExecutionScope(StrictModel):
    mode: Literal["boundary"] = "boundary"
    boundary: Literal[
        "configured_outputs",
        "preprocessed_dwi",
        "registered_masks",
        "tractography_inputs",
        "tractography_outputs",
        "parcellation_outputs",
        "evaluation_outputs",
    ] = "configured_outputs"


class QcThresholdPair(StrictModel):
    """Optional policy thresholds for one measured QC quantity."""

    warning: float | None = Field(default=None, ge=0)
    fail: float | None = Field(default=None, ge=0)


class QualityControlThresholds(StrictModel):
    """Dataset-sensitive thresholds; hard integrity checks are not configurable."""

    eddy_max_absolute_motion_mm: QcThresholdPair = Field(
        default_factory=QcThresholdPair
    )
    eddy_max_relative_motion_mm: QcThresholdPair = Field(
        default_factory=QcThresholdPair
    )
    eddy_max_outlier_slice_fraction: QcThresholdPair = Field(
        default_factory=QcThresholdPair
    )
    brain_mask_min_fraction: QcThresholdPair = Field(default_factory=QcThresholdPair)
    brain_mask_max_fraction: QcThresholdPair = Field(default_factory=QcThresholdPair)
    registration_min_nmi: QcThresholdPair = Field(default_factory=QcThresholdPair)
    registered_mask_min_brain_overlap_fraction: QcThresholdPair = Field(
        default_factory=QcThresholdPair
    )
    ventricle_correction_min_retained_seed_fraction: QcThresholdPair = Field(
        default_factory=QcThresholdPair
    )
    five_tissue_max_sum_deviation: QcThresholdPair = Field(
        default_factory=QcThresholdPair
    )
    tractography_min_acceptance_fraction: QcThresholdPair = Field(
        default_factory=QcThresholdPair
    )
    probability_max_mean_entropy: QcThresholdPair = Field(
        default_factory=QcThresholdPair
    )
    probability_min_assigned_fraction: QcThresholdPair = Field(
        default_factory=QcThresholdPair
    )

    @model_validator(mode="after")
    def validate_threshold_pairs(self) -> "QualityControlThresholds":
        maximum_metrics = {
            "eddy_max_absolute_motion_mm",
            "eddy_max_relative_motion_mm",
            "eddy_max_outlier_slice_fraction",
            "brain_mask_max_fraction",
            "five_tissue_max_sum_deviation",
            "probability_max_mean_entropy",
        }
        fraction_metrics = {
            "eddy_max_outlier_slice_fraction",
            "brain_mask_min_fraction",
            "brain_mask_max_fraction",
            "registered_mask_min_brain_overlap_fraction",
            "ventricle_correction_min_retained_seed_fraction",
            "tractography_min_acceptance_fraction",
            "probability_max_mean_entropy",
            "probability_min_assigned_fraction",
        }
        for name in type(self).model_fields:
            pair = getattr(self, name)
            values = [value for value in (pair.warning, pair.fail) if value is not None]
            if name in fraction_metrics and any(value > 1 for value in values):
                raise ValueError(
                    f"quality-control fraction {name} must be between 0 and 1"
                )
            if pair.warning is None or pair.fail is None:
                continue
            if name in maximum_metrics and pair.warning > pair.fail:
                raise ValueError(f"{name}.warning must not exceed {name}.fail")
            if name not in maximum_metrics and pair.fail > pair.warning:
                raise ValueError(f"{name}.fail must not exceed {name}.warning")
        return self


class QualityControl(StrictModel):
    """Mandatory subject-level QC policy and numerical tolerances."""

    policy: Literal["general_research_v1"] = "general_research_v1"
    thresholds: QualityControlThresholds = Field(
        default_factory=QualityControlThresholds
    )
    affine_tolerance_mm: float = Field(default=1e-3, gt=0)
    stop_on_stage_fail: bool = False
    # "accept": a qform that is the float32-quaternion encoding of the sform is
    # not a NIFTI_QFORM_SFORM_CONFLICT (see neurosnake.spatial.GridPolicy).
    qform_quaternion_precision: Literal["error", "accept"] = "error"
    probability_tolerance: float = Field(default=1e-6, gt=0)
    probability_sum_tolerance: float = Field(default=1e-4, gt=0)


class StochasticControl(StrictModel):
    mode: Literal["uncontrolled", "regression", "scientific_ensemble"] = "uncontrolled"
    master_seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    replicate_id: str | None = None
    scientific_run_id: str | None = None

    @model_validator(mode="after")
    def validate_control(self) -> "StochasticControl":
        if self.mode != "uncontrolled":
            if self.master_seed is None or not (self.replicate_id or "").strip():
                raise ValueError(
                    "controlled mode requires master_seed and replicate_id"
                )
            if not (self.scientific_run_id or "").strip():
                raise ValueError("controlled mode requires scientific_run_id")
        return self


class ToolCommandOptions(StrictModel):
    defaults: dict[str, Any] = Field(default_factory=dict)
    contexts: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ToolSuiteOptions(RootModel[dict[str, ToolCommandOptions]]):
    pass


class ToolOptions(StrictModel):
    fsl: ToolSuiteOptions = Field(default_factory=lambda: ToolSuiteOptions({}))
    mrtrix: ToolSuiteOptions = Field(default_factory=lambda: ToolSuiteOptions({}))
    ants: ToolSuiteOptions = Field(default_factory=lambda: ToolSuiteOptions({}))
    freesurfer: ToolSuiteOptions = Field(default_factory=lambda: ToolSuiteOptions({}))

    @model_validator(mode="after")
    def validate_registry(self) -> "ToolOptions":
        from .tool_options import validate_tool_options

        validate_tool_options(self.model_dump())
        return self


class FiveTissueType(StrictModel):
    """Source of the five-tissue-type image ``fod/5TT_t1.mif`` in T1 space.

    ``fsl`` (the behaviour when the block is absent) runs ``5ttgen fsl`` on the
    debiased T1. ``provided`` converts an existing 5TT image on the input T1 grid
    instead, for data where FSL FIRST cannot segment the subcortical structures.
    """

    source: Literal["fsl", "provided"] = "fsl"
    path: str | None = None

    @model_validator(mode="after")
    def path_matches_source(self) -> "FiveTissueType":
        has_path = bool(self.path and str(self.path).strip())
        if self.source == "provided" and not has_path:
            raise ValueError("five_tt.source 'provided' requires five_tt.path")
        if has_path and not Path(str(self.path)).expanduser().is_absolute():
            raise ValueError("five_tt.path must be an absolute path")
        if self.source == "fsl" and self.path is not None:
            raise ValueError("five_tt.path is read only with five_tt.source 'provided'")
        return self


class RunSpec(StrictModel):
    """Canonical, complete NeuroSnake configuration accepted by the workflow."""

    schema_version: Literal["1.0.0"] = RUN_SPEC_SCHEMA_VERSION
    input_path: str
    output_path: str
    oasis_brain_masks_ants: str = ""
    fsl_templates: str = ""
    input_layout: InputLayout = Field(default_factory=InputLayout)
    input_data: InputData = Field(default_factory=InputData)
    dwi_preprocessing: DwiPreprocessing = Field(default_factory=DwiPreprocessing)
    output_layout: OutputLayout = Field(default_factory=OutputLayout)
    pipeline_settings: PipelineSettings
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    singularity: SingularitySettings = Field(default_factory=SingularitySettings)
    resources: Resources = Field(default_factory=Resources)
    masks: Masks
    enabled_stages: list[str | dict[str, Any]]
    WTA_tractography: WtaTractography | None = None
    connectivity_weighting: Literal["unit", "path_length"] | None = None
    connectivity_parcellation: ConnectivityParcellation | None = None
    compartment_quant: CompartmentQuant | None = None
    execution_scope: ExecutionScope = Field(default_factory=ExecutionScope)
    quality_control: QualityControl = Field(default_factory=QualityControl)
    stochastic_control: StochasticControl = Field(default_factory=StochasticControl)
    midline_exclusion: MidlineExclusion = Field(default_factory=MidlineExclusion)
    midline_mask: MidlineMask = Field(default_factory=MidlineMask)
    mask_registration_fs: MaskRegistrationFs = Field(default_factory=MaskRegistrationFs)
    probtrackx_compute: Literal["gpu", "cpu"] = "cpu"
    probtrackx_fsl: ProbtrackxFsl = Field(default_factory=ProbtrackxFsl)
    probtrackx_post: ProbtrackxPost | None = None
    mrtrix_tractography: MrtrixTractography = Field(default_factory=MrtrixTractography)
    tckgen: TckgenSettings = Field(default_factory=TckgenSettings)
    tensor_fit: TensorFit = Field(default_factory=TensorFit)
    tool_options: ToolOptions = Field(default_factory=ToolOptions)
    thalamic_nuclei_reference: ThalamicNucleiReference | None = None
    thalamic_convergence: ThalamicConvergence | None = None
    multishell: bool | None = None
    mrtrix_nifti_export: bool = False
    five_tt: FiveTissueType | None = None
    threads: int = Field(default=15, gt=0)
    random_seed: int = Field(default=42, ge=0)
    neurosnake_debug: bool = False

    @field_validator("input_path", "output_path")
    @classmethod
    def required_path(cls, value: str) -> str:
        if not str(value).strip():
            raise ValueError("must not be blank")
        return str(value)

    @model_validator(mode="after")
    def validate_dependencies(self) -> "RunSpec":
        compartments = set(self.pipeline_settings.compartments)
        for hemisphere in self.pipeline_settings.hemispheres:
            configured = getattr(self.masks, hemisphere).target_mask_dir
            missing = compartments.difference(configured)
            if missing:
                raise ValueError(
                    f"masks.{hemisphere}.target_mask_dir is missing compartments: "
                    + ", ".join(sorted(missing))
                )
        if self.connectivity_weighting and self.WTA_tractography is None:
            raise ValueError("connectivity_weighting requires WTA_tractography")
        if self.thalamic_convergence and self.thalamic_convergence.enabled:
            if (
                not self.thalamic_nuclei_reference
                or not self.thalamic_nuclei_reference.enabled
            ):
                raise ValueError(
                    "enabled thalamic_convergence requires thalamic_nuclei_reference.enabled"
                )
        _validate_enabled_stages(self.enabled_stages)
        if self.tckgen.profile == "p3_native_union_stop":
            tckgen_options = self.tool_options.mrtrix.root.get("tckgen")
            if tckgen_options and (tckgen_options.defaults or tckgen_options.contexts):
                raise ValueError(
                    "tool_options.mrtrix.tckgen cannot override the sealed "
                    "p3_native_union_stop profile; use a versioned profile"
                )
        return self

    def runtime_dict(self) -> dict[str, Any]:
        """Return the canonical mapping consumed by the current Snakefile."""
        result = self.model_dump(by_alias=True, exclude_none=True)
        result.pop("schema_version", None)
        return result


class ResolutionSource(StrictModel):
    layer: str
    kind: Literal["upstream_default", "neurosnake_default", "layer", "derived"] = "layer"


class ResolvedRunSpec(StrictModel):
    schema_version: Literal["1.0.0"] = RUN_SPEC_SCHEMA_VERSION
    config: RunSpec
    sources: dict[str, ResolutionSource] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    layers: list[str] = Field(default_factory=list)

    def runtime_dict(self) -> dict[str, Any]:
        return self.config.runtime_dict()


_DIRECT_STAGES = {
    "preprocess",
    "synthstrip_validation",
    "create_midline_mask_fsl",
    "create_midline_mask_mrtrix",
    "t1_brain_ants",
    "exclusion_masks_ants",
    "exclusion_masks_fsl",
    "exclusion_masks_fs",
    "bedpostx_cpu",
    "bedpostx_gpu",
    "5tt_mrtrix",
    "tensor_fit_fsl",
    "tensor_fit_mrtrix",
    "dwi_shell_summary",
    "multishell_fod_mrtrix",
    "singleshell_fod_mrtrix",
    # Deprecated direct tractography selectors remain accepted for compatibility.
    "define_fsl_single_targets",
    "define_fsl_composite_targets",
    "tractography_single_target_fsl",
    "tractography_composite_target_fsl",
    "single_target_post_tract_fsl",
    "composite_post_tract_fsl",
    "tractography_single_target_mrtrix",
    "tractography_composite_target_mrtrix",
    "seed_t12dwi_ants",
    "composite_post_tract_fsl_single_targets",
    "composite_post_tract_fsl_composite_targets",
}
_GROUPED_STAGES = {
    "seed_mni2dwi": {"ants", "fsl", "fs"},
    "target_left_to_DWI": {"ants", "fsl", "fs"},
    "target_right_to_DWI": {"ants", "fsl", "fs"},
    "tensor_fit": {"fsl", "mrtrix"},
}


def _validate_enabled_stages(stages: Sequence[Any]) -> None:
    for index, entry in enumerate(stages):
        if isinstance(entry, str):
            if entry not in _DIRECT_STAGES and not any(
                entry == f"{base}_{backend}"
                for base, backends in _GROUPED_STAGES.items()
                for backend in backends
            ):
                raise ValueError(f"enabled_stages[{index}] has unknown stage {entry!r}")
            continue
        if not isinstance(entry, Mapping) or len(entry) != 1:
            raise ValueError(
                f"enabled_stages[{index}] must be a stage string or one-key mapping"
            )
        base, raw_backends = next(iter(entry.items()))
        if base not in _GROUPED_STAGES:
            raise ValueError(
                f"enabled_stages[{index}] has unknown grouped stage {base!r}"
            )
        if isinstance(raw_backends, bool):
            continue
        if isinstance(raw_backends, Mapping):
            raw_backends = raw_backends.get("algorithms", raw_backends.get("backends"))
        if isinstance(raw_backends, str):
            raw_backends = [raw_backends]
        if not isinstance(raw_backends, list) or not raw_backends:
            raise ValueError(f"enabled_stages[{index}].{base} must select backends")
        invalid = set(str(item) for item in raw_backends).difference(
            _GROUPED_STAGES[base]
        )
        if invalid:
            raise ValueError(
                f"enabled_stages[{index}].{base} has unsupported backends: "
                + ", ".join(sorted(invalid))
            )


def deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        result = copy.deepcopy(base)
        for key, value in override.items():
            result[key] = (
                deep_merge(result[key], value)
                if key in result
                else copy.deepcopy(value)
            )
        return result
    return copy.deepcopy(override)


def _normalize_layer(
    layer: Mapping[str, Any], source: str, warnings: list[str]
) -> dict[str, Any]:
    if not isinstance(layer, Mapping):
        raise ConfigError(
            "CONFIG_ROOT_TYPE",
            "Configuration root must be a YAML mapping.",
            path=source,
        )
    normalized = copy.deepcopy(dict(layer))
    if "enabled_stages" in normalized and "enabled_rules" in normalized:
        raise ConfigError(
            "CONFIG_STAGE_KEY_CONFLICT",
            "enabled_stages and deprecated enabled_rules cannot occur in the same layer.",
            path=source,
        )
    if "enabled_rules" in normalized:
        normalized["enabled_stages"] = normalized.pop("enabled_rules")
        warnings.append(f"{source}: {STAGE_SELECTOR_DEPRECATED}")
    if "enabled_stages" in normalized:
        if normalized["enabled_stages"] is None:
            raise ConfigError(
                "CONFIG_STAGE_SELECTOR_NULL",
                "enabled_stages must be a YAML list; explicit null is not allowed.",
                path=source,
            )
        if not isinstance(normalized["enabled_stages"], list):
            raise ConfigError(
                "CONFIG_STAGE_SELECTOR_TYPE",
                "enabled_stages must be a YAML list.",
                path=source,
            )
    return normalized


def _record_sources(
    value: Any,
    layer: str,
    destination: dict[str, ResolutionSource],
    prefix: str = "",
) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            pointer = f"{prefix}/{str(key).replace('~', '~0').replace('/', '~1')}"
            _record_sources(item, layer, destination, pointer)
    else:
        destination[prefix or "/"] = ResolutionSource(layer=layer)


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError("CONFIG_READ_FAILED", str(exc), path=str(path)) from exc
    except yaml.YAMLError as exc:
        raise ConfigError("CONFIG_YAML_INVALID", str(exc), path=str(path)) from exc
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ConfigError(
            "CONFIG_ROOT_TYPE",
            "Configuration root must be a YAML mapping.",
            path=str(path),
        )
    return loaded


def resolve_run_spec(paths: Sequence[str | Path]) -> ResolvedRunSpec:
    if not paths:
        raise ConfigError(
            "CONFIG_MISSING", "At least one configuration file is required."
        )
    merged: dict[str, Any] = {}
    warnings: list[str] = []
    sources: dict[str, ResolutionSource] = {}
    layer_names: list[str] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        source = str(path)
        layer = _normalize_layer(load_yaml_mapping(path), source, warnings)
        merged = deep_merge(merged, layer)
        _record_sources(layer, source, sources)
        layer_names.append(source)
    legacy_tckgen = merged.get("tckgen") or {}
    if (
        isinstance(legacy_tckgen, Mapping)
        and legacy_tckgen.get("profile", "legacy_act") == "legacy_act"
    ):
        aliases = {
            "algorithm": "algorithm",
            "select": "select",
            "seeds": "seeds",
            "step": "step_size_mm",
            "angle": "angle_degrees",
            "minlength": "minimum_length_mm",
            "maxlength": "maximum_length_mm",
            "cutoff": "cutoff",
            "backtrack": "backtrack",
            "crop_at_gmwmi": "crop_at_gmwmi",
        }
        defaults = (
            merged.setdefault("tool_options", {})
            .setdefault("mrtrix", {})
            .setdefault("tckgen", {})
            .setdefault("defaults", {})
        )
        derived = False
        for old_name, option_name in aliases.items():
            if old_name in legacy_tckgen and option_name not in defaults:
                defaults[option_name] = copy.deepcopy(legacy_tckgen[old_name])
                sources[f"/tool_options/mrtrix/tckgen/defaults/{option_name}"] = (
                    ResolutionSource(layer=f"legacy tckgen.{old_name}", kind="derived")
                )
                derived = True
        if derived:
            warnings.append(
                "top-level tckgen command parameters are deprecated aliases; "
                "move them to tool_options.mrtrix.tckgen.defaults"
            )
    merged.setdefault("schema_version", RUN_SPEC_SCHEMA_VERSION)
    if "enabled_stages" not in merged:
        raise ConfigError(
            "CONFIG_STAGE_SELECTOR_MISSING",
            "Pipeline stages are not set; define enabled_stages as a YAML list.",
        )
    try:
        spec = RunSpec.model_validate(merged)
    except ValidationError as exc:
        first = exc.errors(include_url=False)[0]
        path = "/" + "/".join(str(part) for part in first.get("loc", ()))
        raise ConfigError(
            "CONFIG_SCHEMA_INVALID",
            first.get("msg", "Invalid configuration"),
            path=path,
            hint="Run 'neurosnake validate --format json' for all validation errors.",
            details=exc.errors(include_url=False),
        ) from exc
    # Make defaults just as auditable as explicit YAML values.  Explicit layer
    # records remain authoritative; only absent leaf pointers are filled here.
    default_sources: dict[str, ResolutionSource] = {}
    _record_sources(
        spec.model_dump(exclude_none=True), "RunSpec default", default_sources
    )
    for pointer in default_sources:
        sources.setdefault(
            pointer,
            ResolutionSource(layer="RunSpec default", kind="neurosnake_default"),
        )
    return ResolvedRunSpec(
        config=spec,
        sources=sources,
        warnings=warnings,
        layers=layer_names,
    )


def write_run_spec_schema(path: str | Path) -> None:
    from .tool_options import REGISTRY

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    schema = RunSpec.model_json_schema(mode="validation")
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://neurosnake.dev/schema/run-spec/1.0.0"
    primitive_types = {
        "bool": "boolean",
        "int": "integer",
        "float": "number",
        "str": "string",
        "choice": "string",
        "str_list": "array",
    }
    suite_properties: dict[str, Any] = {}
    for suite, commands in REGISTRY.items():
        command_properties: dict[str, Any] = {}
        for command_name, command in commands.items():
            option_properties: dict[str, Any] = {}
            for option_name, option in command.options.items():
                option_schema: dict[str, Any] = {"type": primitive_types[option.kind]}
                if option.kind == "str_list":
                    option_schema["items"] = {"type": "string"}
                if option.choices:
                    option_schema["enum"] = list(option.choices)
                if option.minimum is not None:
                    option_schema["minimum"] = option.minimum
                if option.maximum is not None:
                    option_schema["maximum"] = option.maximum
                if option.description:
                    option_schema["description"] = option.description
                option_properties[option_name] = option_schema
            value_schema = {
                "type": "object",
                "properties": option_properties,
                "additionalProperties": False,
            }
            context_properties = {
                context: copy.deepcopy(value_schema)
                for context in command.contexts
                if context != "default"
            }
            command_properties[command_name] = {
                "type": "object",
                "additionalProperties": False,
                "description": f"Options for {command.executable}. {command.documentation}",
                "properties": {
                    "defaults": copy.deepcopy(value_schema),
                    "contexts": {
                        "type": "object",
                        "properties": context_properties,
                        "additionalProperties": False,
                    },
                },
            }
        suite_properties[suite] = {
            "type": "object",
            "properties": command_properties,
            "additionalProperties": False,
        }
    schema["$defs"]["ToolOptions"] = {
        "type": "object",
        "properties": suite_properties,
        "additionalProperties": False,
    }
    schema.setdefault("allOf", []).extend(
        [
            {
                "if": {"required": ["connectivity_weighting"]},
                "then": {"required": ["WTA_tractography"]},
            },
            {
                "if": {
                    "properties": {
                        "thalamic_convergence": {
                            "required": ["enabled"],
                            "properties": {"enabled": {"const": True}},
                        }
                    },
                    "required": ["thalamic_convergence"],
                },
                "then": {
                    "required": ["thalamic_nuclei_reference"],
                    "properties": {
                        "thalamic_nuclei_reference": {
                            "required": ["enabled"],
                            "properties": {"enabled": {"const": True}},
                        }
                    },
                },
            },
        ]
    )
    destination.write_text(
        json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

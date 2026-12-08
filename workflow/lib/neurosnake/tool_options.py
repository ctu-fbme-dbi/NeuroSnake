"""Typed, allow-listed options for external neuroimaging commands.

The registry deliberately contains semantic option names rather than an arbitrary
``extra_args`` string.  It is therefore possible to validate a run without
executing a container and to render an argv without invoking a shell.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


OptionKind = Literal["bool", "int", "float", "str", "choice", "str_list"]


@dataclass(frozen=True)
class Option:
    flag: str
    kind: OptionKind = "str"
    default: Any = None
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    repeat: bool = False
    description: str = ""


@dataclass(frozen=True)
class Command:
    executable: str
    documentation: str
    options: dict[str, Option] = field(default_factory=dict)
    contexts: tuple[str, ...] = ("default",)


def _o(flag: str, kind: OptionKind = "str", **kwargs: Any) -> Option:
    return Option(flag=flag, kind=kind, **kwargs)


FSL_DOCS = "https://fsl.fmrib.ox.ac.uk/fsl/docs/"
MRTRIX_DOCS = "https://mrtrix.readthedocs.io/en/latest/reference/commands/"
ANTS_DOCS = "https://github.com/ANTsX/ANTs/wiki/"
FS_DOCS = "https://surfer.nmr.mgh.harvard.edu/fswiki/"


# Commands with an empty option mapping are still registered: NeuroSnake invokes
# them, but currently owns all of their positional arguments and wiring.
REGISTRY: dict[str, dict[str, Command]] = {
    "fsl": {
        "bet": Command("bet", FSL_DOCS + "structural/bet.html", {
            "fractional_intensity": _o("-f", "float", minimum=0, maximum=1),
            "vertical_gradient": _o("-g", "float", minimum=-1, maximum=1),
            "robust": _o("-R", "bool"), "bias_and_neck_cleanup": _o("-B", "bool"),
        }),
        "fast": Command("fast", FSL_DOCS + "structural/fast.html", {
            "classes": _o("-n", "int", minimum=2, maximum=10),
            "image_type": _o("-t", "choice", choices=("1", "2", "3", "4")),
            "bias_iterations": _o("-I", "int", minimum=1),
            "bias_smoothing": _o("-l", "float", minimum=0),
            "spatial_smoothing": _o("-f", "float", minimum=0),
        }),
        "flirt": Command("flirt", FSL_DOCS + "registration/flirt/index.html", {
            "degrees_of_freedom": _o("-dof", "int", minimum=3, maximum=12),
            "cost": _o("-cost", "choice", choices=("mutualinfo", "corratio", "normcorr", "normmi", "leastsq", "labeldiff", "bbr")),
            "search_angle_x": _o("-searchrx", "str_list"),
            "search_angle_y": _o("-searchry", "str_list"),
            "search_angle_z": _o("-searchrz", "str_list"),
            "interpolation": _o("-interp", "choice", choices=("trilinear", "nearestneighbour", "sinc", "spline")),
        }),
        "fnirt": Command("fnirt", FSL_DOCS + "registration/fnirt/index.html", {
            "warp_resolution": _o("--warpres", "str"),
            "subsampling": _o("--subsamp", "str"),
            "iterations": _o("--miter", "str"),
            "regularization_model": _o("--regmod", "choice", choices=("membrane_energy", "bending_energy")),
        }),
        "applywarp": Command("applywarp", FSL_DOCS + "registration/fnirt/user_guide.html", {
            "interpolation": _o("--interp", "choice", choices=("nn", "trilinear", "sinc", "spline")),
            "supersampling": _o("--super", "bool"),
        }),
        "convertwarp": Command("convertwarp", FSL_DOCS + "registration/fnirt/user_guide.html"),
        "invwarp": Command("invwarp", FSL_DOCS + "registration/fnirt/user_guide.html"),
        "epi_reg": Command("epi_reg", FSL_DOCS + "registration/epi_reg.html"),
        "fslmaths": Command("fslmaths", FSL_DOCS + "utilities/fslutils.html"),
        "fslroi": Command("fslroi", FSL_DOCS + "utilities/fslutils.html"),
        "fslmerge": Command("fslmerge", FSL_DOCS + "utilities/fslutils.html"),
        "bedpostx": Command("bedpostx", FSL_DOCS + "diffusion/bedpostx.html", {
            "fibres": _o("-n", "int", minimum=1), "weight": _o("-w", "float", minimum=0),
            "burnin": _o("-b", "int", minimum=0), "jumps": _o("-j", "int", minimum=1),
            "sample_every": _o("-s", "int", minimum=1), "model": _o("-model", "int", minimum=1, maximum=3),
        }),
        "bedpostx_gpu": Command("bedpostx_gpu", FSL_DOCS + "diffusion/bedpostx.html", {
            "fibres": _o("-n", "int", minimum=1), "weight": _o("-w", "float", minimum=0),
            "burnin": _o("-b", "int", minimum=0), "jumps": _o("-j", "int", minimum=1),
            "sample_every": _o("-s", "int", minimum=1), "model": _o("-model", "int", minimum=1, maximum=3),
        }),
        "probtrackx2": Command("probtrackx2", FSL_DOCS + "diffusion/probtrackx.html", {
            "samples": _o("--nsamples", "int", minimum=1),
            "steps_per_sample": _o("--nsteps", "int", minimum=1),
            "step_length_mm": _o("--steplength", "float", minimum=0),
            "curvature_threshold": _o("--cthr", "float", minimum=0, maximum=1),
            "fibre_threshold": _o("--fibthresh", "float", minimum=0, maximum=1),
            "distance_correction": _o("--pd", "bool"), "loop_check": _o("--loopcheck", "bool"),
            "one_way_condition": _o("--onewaycondition", "bool"),
            "use_anisotropy": _o("--usef", "bool"), "rand_fib": _o("--randfib", "int", minimum=0, maximum=2),
        }, contexts=("default", "single_target", "composite_target", "reverse_tract")),
        "probtrackx2_gpu": Command("probtrackx2_gpu", FSL_DOCS + "diffusion/probtrackx.html", {
            "samples": _o("--nsamples", "int", minimum=1),
            "steps_per_sample": _o("--nsteps", "int", minimum=1),
            "step_length_mm": _o("--steplength", "float", minimum=0),
            "curvature_threshold": _o("--cthr", "float", minimum=0, maximum=1),
            "fibre_threshold": _o("--fibthresh", "float", minimum=0, maximum=1),
            "distance_correction": _o("--pd", "bool"), "loop_check": _o("--loopcheck", "bool"),
            "one_way_condition": _o("--onewaycondition", "bool"),
        }, contexts=("default", "single_target", "composite_target", "reverse_tract")),
        "dtifit": Command("dtifit", FSL_DOCS + "diffusion/dtifit.html", {
            "weighted_least_squares": _o("--wls", "bool"), "save_tensor": _o("--save_tensor", "bool"),
        }),
    },
    "mrtrix": {
        "mrconvert": Command("mrconvert", MRTRIX_DOCS + "mrconvert.html", {"strides": _o("-strides"), "datatype": _o("-datatype")}),
        "dwiextract": Command("dwiextract", MRTRIX_DOCS + "dwiextract.html", {"bzero": _o("-bzero", "bool"), "no_bzero": _o("-no_bzero", "bool"), "shells": _o("-shells", "str")}),
        "mrmath": Command("mrmath", MRTRIX_DOCS + "mrmath.html"),
        "dwidenoise": Command("dwidenoise", MRTRIX_DOCS + "dwidenoise.html", {"extent": _o("-extent"), "estimator": _o("-estimator", "choice", choices=("Exp1", "Exp2"))}),
        "mrdegibbs": Command("mrdegibbs", MRTRIX_DOCS + "mrdegibbs.html", {"axes": _o("-axes"), "nshifts": _o("-nshifts", "int", minimum=1), "minW": _o("-minW", "int", minimum=1), "maxW": _o("-maxW", "int", minimum=1)}),
        "dwifslpreproc": Command("dwifslpreproc", MRTRIX_DOCS + "dwifslpreproc.html", {"rpe_mode": _o("-rpe", "choice", choices=("none", "pair", "all", "header")), "pe_dir": _o("-pe_dir"), "align_seepi": _o("-align_seepi", "bool")}),
        "dwibiascorrect": Command("dwibiascorrect", MRTRIX_DOCS + "dwibiascorrect.html", {"algorithm": _o("", "choice", choices=("ants", "fsl")), "bias": _o("-bias", "bool")}),
        "dwi2mask": Command("dwi2mask", MRTRIX_DOCS + "dwi2mask.html", {"algorithm": _o("", "choice", choices=("legacy", "mean", "median", "hdbet"))}),
        "dwinormalise": Command("dwinormalise", MRTRIX_DOCS + "dwinormalise.html"),
        "dwi2response": Command("dwi2response", MRTRIX_DOCS + "dwi2response.html", {"algorithm": _o("", "choice", choices=("dhollander", "fa", "manual", "msmt_5tt", "tax", "tournier")), "lmax": _o("-lmax", "str")}),
        "dwi2fod": Command("dwi2fod", MRTRIX_DOCS + "dwi2fod.html", {"algorithm": _o("", "choice", choices=("csd", "msmt_csd")), "lmax": _o("-lmax", "str")}),
        "dwi2tensor": Command("dwi2tensor", MRTRIX_DOCS + "dwi2tensor.html", {"ols": _o("-ols", "bool"), "iter": _o("-iter", "int", minimum=0)}),
        "tensor2metric": Command("tensor2metric", MRTRIX_DOCS + "tensor2metric.html"),
        "tckgen": Command("tckgen", MRTRIX_DOCS + "tckgen.html", {
            "algorithm": _o("-algorithm", "choice", choices=("FACT", "iFOD1", "iFOD2", "Nulldist1", "Nulldist2", "SD_Stream", "Seedtest")),
            "select": _o("-select", "int", minimum=1), "seeds": _o("-seeds", "int", minimum=1),
            "step_size_mm": _o("-step", "float", minimum=0), "angle_degrees": _o("-angle", "float", minimum=0, maximum=180),
            "minimum_length_mm": _o("-minlength", "float", minimum=0), "maximum_length_mm": _o("-maxlength", "float", minimum=0),
            "cutoff": _o("-cutoff", "float", minimum=0), "trials": _o("-trials", "int", minimum=1),
            "downsample": _o("-downsample", "int", minimum=1), "backtrack": _o("-backtrack", "bool"),
            "crop_at_gmwmi": _o("-crop_at_gmwmi", "bool"), "stop": _o("-stop", "bool"),
        }, contexts=("default", "single_target", "composite_target", "reverse_tract")),
        "tcksift2": Command("tcksift2", MRTRIX_DOCS + "tcksift2.html", {"regularisation_tikhonov": _o("-reg_tikhonov", "float", minimum=0), "regularisation_tv": _o("-reg_tv", "float", minimum=0), "iterations": _o("-niter", "int", minimum=1)}),
        "tckedit": Command("tckedit", MRTRIX_DOCS + "tckedit.html"),
        "tckmap": Command("tckmap", MRTRIX_DOCS + "tckmap.html", {"contrast": _o("-contrast"), "stat_vox": _o("-stat_vox"), "precise": _o("-precise", "bool")}),
        "mrcalc": Command("mrcalc", MRTRIX_DOCS + "mrcalc.html"),
        "mrcat": Command("mrcat", MRTRIX_DOCS + "mrcat.html"),
        "5ttgen": Command("5ttgen", MRTRIX_DOCS + "5ttgen.html", {"algorithm": _o("", "choice", choices=("fsl", "freesurfer", "gif", "hsvs")), "nocrop": _o("-nocrop", "bool"), "sgm_amyg_hipp": _o("-sgm_amyg_hipp", "bool")}),
        "5tt2gmwmi": Command("5tt2gmwmi", MRTRIX_DOCS + "5tt2gmwmi.html"),
    },
    "ants": {
        "N4BiasFieldCorrection": Command("N4BiasFieldCorrection", ANTS_DOCS + "N4BiasFieldCorrection", {"dimension": _o("-d", "choice", choices=("2", "3", "4")), "shrink_factor": _o("-s", "int", minimum=1), "convergence": _o("-c"), "bspline_fitting": _o("-b")}),
        "antsBrainExtraction": Command("antsBrainExtraction.sh", ANTS_DOCS + "Anatomy-of-an-antsBrainExtraction.sh-call", {"dimension": _o("-d", "choice", choices=("2", "3")), "keep_temporary_files": _o("-k", "bool")}),
        "antsRegistrationSyN": Command("antsRegistrationSyN.sh", ANTS_DOCS + "Anatomy-of-an-antsRegistrationSyNQuick.sh-call", {"dimension": _o("-d", "choice", choices=("2", "3")), "transform_type": _o("-t"), "precision": _o("-p", "choice", choices=("f", "d"))}),
        "antsRegistrationSyNQuick": Command("antsRegistrationSyNQuick.sh", ANTS_DOCS + "Anatomy-of-an-antsRegistrationSyNQuick.sh-call", {"dimension": _o("-d", "choice", choices=("2", "3")), "transform_type": _o("-t"), "precision": _o("-p", "choice", choices=("f", "d"))}),
        "antsApplyTransforms": Command("antsApplyTransforms", ANTS_DOCS + "Forward-and-inverse-warps-for-warping-images%2C-pointsets-and-Jacobians", {"dimension": _o("-d", "choice", choices=("2", "3", "4")), "interpolation": _o("-n"), "float": _o("--float", "bool"), "default_value": _o("--default-value", "float")}),
        "Atropos": Command("Atropos", ANTS_DOCS + "Atropos", {"dimension": _o("-d", "choice", choices=("2", "3")), "initialization": _o("-i"), "convergence": _o("-c"), "mrf": _o("-m"), "likelihood": _o("-k")}),
        "ThresholdImage": Command("ThresholdImage", ANTS_DOCS + "Image-Utilities"),
        "ImageMath": Command("ImageMath", ANTS_DOCS + "Image-Utilities"),
    },
    "freesurfer": {
        "mri_synthstrip": Command("mri_synthstrip", FS_DOCS + "SynthStrip", {"border_mm": _o("-b", "float", minimum=0), "no_csf": _o("--no-csf", "bool"), "gpu": _o("--gpu", "bool")}),
        "mri_synthmorph": Command("mri_synthmorph", FS_DOCS + "SynthMorph", {"model": _o("", "choice", choices=("rigid", "affine", "joint", "deform")), "extent": _o("-e", "int", minimum=1), "steps": _o("-n", "int", minimum=1)}),
        "recon_all": Command("recon-all", FS_DOCS + "recon-all", {"hires": _o("-hires", "bool")}),
        "segment_thalamic_nuclei": Command("segmentThalamicNuclei.sh", FS_DOCS + "ThalamicNuclei"),
    },
}


def _type_ok(option: Option, value: Any) -> bool:
    if option.kind == "bool":
        return isinstance(value, bool)
    if option.kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if option.kind == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if option.kind in {"str", "choice"}:
        return isinstance(value, str)
    if option.kind == "str_list":
        return isinstance(value, list) and all(isinstance(item, str) for item in value)
    return False


def validate_tool_options(mapping: dict[str, Any]) -> None:
    """Validate a dumped ``tool_options`` mapping against the registry."""
    for suite, commands in mapping.items():
        if suite not in REGISTRY:
            raise ValueError(f"tool_options has unknown suite {suite!r}")
        command_map = commands.get("root", commands) if isinstance(commands, dict) else commands
        for name, settings in command_map.items():
            if name not in REGISTRY[suite]:
                raise ValueError(f"tool_options.{suite} has unknown command {name!r}")
            definition = REGISTRY[suite][name]
            defaults = settings.get("defaults", {})
            contexts = settings.get("contexts", {})
            for context in contexts:
                if context not in definition.contexts or context == "default":
                    raise ValueError(
                        f"tool_options.{suite}.{name}.contexts has unknown context {context!r}"
                    )
            for context, values in [("defaults", defaults), *contexts.items()]:
                for option_name, value in values.items():
                    option = definition.options.get(option_name)
                    path = f"tool_options.{suite}.{name}.{context}.{option_name}"
                    if option is None:
                        raise ValueError(f"{path} is not an exposed option")
                    if not _type_ok(option, value):
                        raise ValueError(f"{path} must have type {option.kind}")
                    if option.choices and str(value) not in option.choices:
                        raise ValueError(f"{path} must be one of {', '.join(option.choices)}")
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        if option.minimum is not None and value < option.minimum:
                            raise ValueError(f"{path} must be >= {option.minimum}")
                        if option.maximum is not None and value > option.maximum:
                            raise ValueError(f"{path} must be <= {option.maximum}")


def resolve_options(
    suite: str, command: str, configured: dict[str, Any] | None = None, context: str = "default"
) -> tuple[dict[str, Any], dict[str, str]]:
    """Resolve upstream defaults, command defaults, then context overrides."""
    definition = REGISTRY[suite][command]
    values = {
        name: option.default for name, option in definition.options.items() if option.default is not None
    }
    sources = {name: "upstream_default" for name in values}
    configured = configured or {}
    for name, value in configured.get("defaults", {}).items():
        values[name], sources[name] = value, "user_default"
    if context != "default":
        for name, value in configured.get("contexts", {}).get(context, {}).items():
            values[name], sources[name] = value, f"user_context:{context}"
    return values, sources


def render_argv(suite: str, command: str, values: dict[str, Any]) -> list[str]:
    """Render validated semantic options as an argv fragment (never shell text)."""
    definition = REGISTRY[suite][command]
    argv: list[str] = []
    for name, value in values.items():
        option = definition.options[name]
        if option.kind == "bool":
            if value:
                argv.append(option.flag)
            continue
        if option.flag:
            argv.append(option.flag)
        if option.kind == "str_list":
            argv.extend(str(item) for item in value)
        else:
            argv.append(str(value))
    return argv


def command_catalog() -> dict[str, Any]:
    return {
        suite: {
            name: {
                "executable": command.executable,
                "documentation": command.documentation,
                "contexts": list(command.contexts),
                "options": {
                    option_name: {
                        "flag": option.flag,
                        "type": option.kind,
                        "default": option.default,
                        "choices": list(option.choices),
                        "minimum": option.minimum,
                        "maximum": option.maximum,
                        "description": option.description,
                    }
                    for option_name, option in command.options.items()
                },
            }
            for name, command in commands.items()
        }
        for suite, commands in REGISTRY.items()
    }

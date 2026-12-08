"""One vocabulary for why a run stops, and the rule that keeps it complete.

Every stable error code belongs to one failure class:

``configuration``
    The request itself is inconsistent (YAML, overlays, profiles, arguments).
``input``
    The data of a subject or of the cohort cannot be processed as configured.
``environment``
    The software the run needs is missing, the wrong version, or does not
    behave as the run assumes (containers, licence, interpreter, Snakemake).
``scientific_contract``
    A product violates an invariant the method depends on (geometry, seeds,
    frozen parameters, receipts). The data may be fine and the code may run;
    the result would not be the declared method.
``resource``
    The job's grant cannot hold the work (cores, memory, GPU).
``scheduler``
    The cluster's job life cycle: wall time, signals, scratch, copy-back, resume.

Two ``environment`` codes are also *retriable* (:data:`RETRIABLE`): storage or the
interpreter did not answer. They say nothing about the data or the method; the
same run can be submitted again, and the process exits 75.

Some ``input`` codes are *subject-skippable* (:data:`SUBJECT_SKIPPABLE`): the audit
measured one subject's own data and found them unfit (decision D3 and its
class). Such a subject is skipped, logged and recorded by
``neurosnake.subject_skip``; the other subjects of the run continue. A run in
which no subject is left, or one started with ``--fail-on-skip``, exits 65
(:data:`EXIT_SUBJECTS_SKIPPED`). No other class is ever skipped.

A registered code names the earliest point where it is detected, the function
that detects it and the regression test that reproduces the failure it was
written for. ``test_failure_taxonomy.py`` enforces the rule: a new blocking
code in the guarded modules fails the suite until it is registered with a
check and a test. A failure class met in production therefore leaves behind a
check that runs before the compute and a test that keeps the check alive.

Standard library only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

CONFIGURATION = "configuration"
INPUT = "input"
ENVIRONMENT = "environment"
SCIENTIFIC_CONTRACT = "scientific_contract"
RESOURCE = "resource"
SCHEDULER = "scheduler"
WORKFLOW = "workflow"  # envelope codes that wrap another failure
UNCLASSIFIED = "unclassified"
CLASSES = (CONFIGURATION, INPUT, ENVIRONMENT, SCIENTIFIC_CONTRACT, RESOURCE, SCHEDULER)

# Earliest detection points, in the order a run meets them.
COHORT_AUDIT = "cohort_audit"      # before submitting, minutes for a cohort
JOB_START = "job_start"            # launcher, before staging
RUN_PREFLIGHT = "run_preflight"    # `neurosnake run`, before Snakemake
WORKFLOW_PARSE = "workflow_parse"  # Snakefile evaluation, also in a dry-run
STAGE = "stage"                    # a rule's own invariant, right after the product exists
LAUNCHER = "launcher"              # run control around Snakemake
DETECTION_POINTS = (COHORT_AUDIT, JOB_START, RUN_PREFLIGHT, WORKFLOW_PARSE, STAGE, LAUNCHER)


@dataclass(frozen=True)
class Failure:
    code: str
    failure_class: str
    detected_at: str
    check: str   # "<path relative to the repository>::<function or marker>"
    test: str    # "<test file relative to the repository>::<test function>"
    summary: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


_AUDIT = "workflow/lib/neurosnake/input_audit.py"
_INPUTS = "workflow/lib/neurosnake/inputs.py"
_T_AUDIT = "workflow/scripts/tests/test_input_audit.py"
_T_ACQ = "workflow/scripts/tests/test_input_audit_acquisition.py"
_T_RES = "workflow/scripts/tests/test_input_resolution.py"
_T_CANARY = "workflow/scripts/tests/test_limits_canary.py"
_ENV = "workflow/lib/neurosnake/environment_check.py"
_T_ENV = "workflow/scripts/tests/test_environment_check.py"
_SKIP = "workflow/lib/neurosnake/subject_skip.py"
_T_SKIP = "workflow/scripts/tests/test_subject_skip.py"


def _entries() -> list[Failure]:
    f = Failure
    return [
        # ---- input: one subject
        f("INPUT_MISSING", INPUT, COHORT_AUDIT, f"{_AUDIT}::audit_phase_pair", f"{_T_AUDIT}::test_cli_runs_isolated_and_reports_a_table",
          "A required image or gradient file is absent."),
        f("INPUT_PROVIDER_INVALID", INPUT, COHORT_AUDIT, f"{_AUDIT}::read_nifti_geometry", f"{_T_RES}::test_phase_pair_spatial_shape_mismatch_is_rejected",
          "An image header or gradient table cannot be read."),
        f("INPUT_COUNT_MISMATCH", INPUT, COHORT_AUDIT, f"{_AUDIT}::audit_phase_pair", f"{_T_AUDIT}::test_image_and_gradient_counts_must_agree",
          "Image volumes, b-values and b-vectors disagree in number."),
        f("INPUT_PHASE_VOLUME_MISMATCH", INPUT, COHORT_AUDIT, f"{_AUDIT}::audit_phase_pair", f"{_T_AUDIT}::test_odd_total_is_the_dwifslpreproc_even_number_failure",
          "The two phase-encoding series differ in length (raw HCP)."),
        f("INPUT_PHASE_GRADIENT_MISMATCH", INPUT, COHORT_AUDIT, f"{_AUDIT}::audit_phase_pair", f"{_T_AUDIT}::test_equal_counts_with_different_gradients_fail",
          "Equal length, but volume i of one series is not volume i of the other."),
        f("INPUT_QFORM_SFORM_CONFLICT", INPUT, COHORT_AUDIT, f"{_AUDIT}::classify_qform_sform", f"{_T_AUDIT}::test_float32_quaternion_qform_is_classified_not_called_a_conflict",
          "The two stored image transforms differ beyond the grid policy (raw HCP)."),
        f("INPUT_GRID_MISMATCH", INPUT, COHORT_AUDIT, f"{_AUDIT}::audit_phase_pair", f"{_T_ACQ}::test_different_slice_count_between_the_two_series_fails",
          "The two series are not on one voxel grid (slice count or orientation)."),
        f("INPUT_NO_B0", INPUT, COHORT_AUDIT, f"{_AUDIT}::audit_gradient_table", f"{_T_ACQ}::test_series_without_a_b0_volume_fails",
          "A series has no b=0 volume; the distortion field cannot be estimated."),
        f("INPUT_NO_DIFFUSION_WEIGHTING", INPUT, COHORT_AUDIT, f"{_AUDIT}::audit_phase_pair", f"{_T_ACQ}::test_a_single_reference_volume_matched_as_the_series_fails",
          "The file matched as the diffusion series holds no diffusion-weighted volume."),
        f("INPUT_REVERSE_B0_ONLY", INPUT, COHORT_AUDIT, f"{_AUDIT}::audit_phase_pair", f"{_T_ACQ}::test_reverse_series_with_only_b0_is_named_as_the_rpe_pair_design",
          "The reverse series holds only b=0 volumes; the paired mode needs every volume twice."),
        f("INPUT_GRADIENT_TABLE_INVALID", INPUT, COHORT_AUDIT, f"{_AUDIT}::audit_gradient_table", f"{_T_ACQ}::test_non_finite_gradient_table_fails",
          "A gradient table holds a non-finite or negative value."),
        f("INPUT_FEW_DIRECTIONS", INPUT, COHORT_AUDIT, f"{_AUDIT}::audit_gradient_table", f"{_T_ACQ}::test_direction_count_per_shell",
          "Fewer than six distinct diffusion directions."),
        f("INPUT_PHASE_ENCODING_NOT_OPPOSED", INPUT, COHORT_AUDIT, f"{_AUDIT}::audit_phase_encoding", f"{_T_ACQ}::test_same_phase_encoding_direction_in_both_sidecars_fails",
          "The sidecars say the two series are not a reversed phase-encoding pair."),
        f("INPUT_T1_NOT_3D", INPUT, COHORT_AUDIT, f"{_AUDIT}::audit_t1", f"{_T_ACQ}::test_t1_variants",
          "The T1 file is not one 3D volume."),
        # ---- input: cohort
        f("COHORT_SHELL_MODE_MIXED", INPUT, COHORT_AUDIT, f"{_AUDIT}::cohort_findings", f"{_T_ACQ}::test_cohort_findings_and_aggregate_carry_no_identifier",
          "Single-shell and multishell subjects in one cohort; one run handles one mode."),
        f("COHORT_SUBJECT_ID_COLLISION", INPUT, COHORT_AUDIT, f"{_AUDIT}::cohort_findings", f"{_T_ACQ}::test_case_only_identifier_difference_is_a_collision",
          "Two subject identifiers differ only in letter case or repeat."),
        f("COHORT_NO_SUBJECT_LEFT", INPUT, JOB_START, f"{_SKIP}::no_subject_left_message", f"{_T_SKIP}::test_from_audit_exits_65_when_no_subject_is_left_and_still_records",
          "Every selected subject was skipped for its own input data; nothing was computed (exit 65)."),
        f("COHORT_SUBJECT_SKIPPED", INPUT, RUN_PREFLIGHT, "workflow/lib/neurosnake/cli.py::_finish_skips", "workflow/scripts/tests/test_subject_skip_cli.py::test_fail_on_skip_processes_the_rest_and_exits_65",
          "At least one subject was skipped and --fail-on-skip was set; the other subjects were processed (exit 65)."),
        # ---- environment
        f("ENV_LIMITS_NOT_ENFORCED", ENVIRONMENT, RUN_PREFLIGHT, "workflow/lib/neurosnake/limits_canary.py::run_limits_canary", f"{_T_CANARY}::test_run_stops_before_snakemake_when_limits_do_not_hold",
          "Snakemake ran more than --cores/--resources allow in the canary workflow."),
        f("ENV_SCHEDULER_LIMITS_UNKNOWN", ENVIRONMENT, WORKFLOW_PARSE, "workflow/lib/neurosnake/snakemake_compat.py::require_enforced_limits", f"{_T_CANARY}::test_unknown_scheduler_stops_the_workflow_unless_measured_or_accepted",
          "The scheduler of the installed Snakemake cannot be checked and enforcement was not measured."),
        f("EDDY_QC_MISSING", ENVIRONMENT, STAGE, "workflow/scripts/eddy_preproc.sh::qc.json", "workflow/scripts/tests/test_eddy_preproc.py::test_wrapper_fails_when_eddyqc_did_not_write_qc_json",
          "eddy_quad produced no report; previously a warning that failed the QC gate after all tractography."),
        f("ENV_INTERPRETER_UNAVAILABLE", ENVIRONMENT, JOB_START, "cluster/job.sh::start_interpreter", "Test/cluster/test_job.py::test_interpreter_that_never_starts_ends_the_job_in_seconds_as_retriable",
          "The environment's interpreter could not be started (for example 'python: Stale file handle', exit 126)."),
        f("ENV_STORAGE_UNAVAILABLE", ENVIRONMENT, JOB_START, f"{_ENV}::check_environment", f"{_T_ENV}::test_a_fault_that_stays_is_retriable_and_bounded",
          "A container, licence, mask or input root did not answer after a bounded retry (stale handle, I/O error, dead mount)."),
        f("ENV_PATH_UNREADABLE", ENVIRONMENT, JOB_START, f"{_ENV}::check_environment", f"{_T_ENV}::test_permission_refused_blocks_at_once_without_retry",
          "Permission refused on a path the run reads; waiting does not help."),
        f("ENV_SKIP_RECORD_NOT_WRITTEN", ENVIRONMENT, RUN_PREFLIGHT, "workflow/lib/neurosnake/cli.py::_announce_skips", "workflow/scripts/tests/test_subject_skip_cli.py::test_run_stops_when_the_record_cannot_be_written",
          "A subject would be left out of a run without its skip record in the output root."),
        # ---- scientific contract
        f("P3_SEED_OUTSIDE_MASK", SCIENTIFIC_CONTRACT, STAGE, "workflow/lib/neurosnake/seed_geometry.py::require_seed_ledger_in_mask", "workflow/scripts/tests/test_seed_geometry.py::test_a_seed_that_is_really_outside_still_stops_the_cell",
          "A recorded seed is not in a seed-mask voxel within the frozen tolerance."),
        f("NIFTI_QFORM_SFORM_CONFLICT", SCIENTIFIC_CONTRACT, STAGE, "workflow/lib/neurosnake/spatial.py::grid_policy_from_setting", "workflow/scripts/tests/test_grid_policy_quaternion_precision.py::test_default_policy_is_unchanged_and_names_the_case",
          "A product's two stored transforms differ beyond the grid policy."),
        # ---- resource
        f("P3_TCKGEN_CORES_INSUFFICIENT", RESOURCE, RUN_PREFLIGHT, "workflow/lib/neurosnake/cli.py::_validate_p3_tckgen_cores", "workflow/scripts/tests/test_p3_tckgen_threads_cli.py::test_p3_native_tckgen_refuses_too_few_cores_before_any_work",
          "The job has fewer cores than the frozen tckgen thread count."),
        f("RESOURCE_ARGUMENT_INVALID", RESOURCE, RUN_PREFLIGHT, "workflow/lib/neurosnake/cli.py::_validate_execution_resources", "workflow/scripts/tests/test_run_spec_cli.py::test_execution_resource_arguments_fail_before_planning",
          "Cores, memory or GPU counts are not usable numbers."),
        f("RESOURCE_MEMORY_BUDGET", RESOURCE, RUN_PREFLIGHT, "workflow/lib/neurosnake/cli.py::_cluster_memory_budget", "workflow/scripts/tests/test_cluster_memory_budget.py::test_pbs_v1_job_cgroup_layout_as_observed_on_the_cluster",
          "The memory budget must come from the job's grant, not from the node."),
        # ---- scheduler
        f("RUN_DEADLINE_REACHED", SCHEDULER, LAUNCHER, "cluster/job.sh::request_run_stop", "Test/cluster/test_job.py::test_run_deadline_stops_cli_and_still_copies_back",
          "The run is stopped before the wall time so that copy-back can finish (a job stopped at the wall time otherwise loses everything)."),
        f("COPYBACK_INCOMPLETE", SCHEDULER, LAUNCHER, "workflow/scripts/incremental_copyback.py::main", "workflow/scripts/tests/test_incremental_copyback.py::test_incremental_pass_copies_finished_outputs_and_never_a_running_job",
          "Finished outputs are copied during the run and the state is recorded (a job that ends inside the final copy otherwise loses outputs)."),
        f("SEED_DESTINATION_NOT_EMPTY", SCHEDULER, RUN_PREFLIGHT, "workflow/lib/neurosnake/cli.py::_seed_output", "Test/cluster/test_job.py::test_seed_variable_is_hidden_from_cli",
          "A resume seeded twice into the same tree could not start."),
    ]


REGISTRY: dict[str, Failure] = {entry.code: entry for entry in _entries()}

# Codes without an entry of their own are classified by prefix. A blocking INPUT_, COHORT_ or
# ENV_ code must be registered (the test enforces it); the prefixes cover the rest.
_PREFIX_CLASSES = (
    (("INPUT_", "COHORT_"), INPUT),
    (("ENV_", "SNAKEMAKE_NOT_FOUND", "PREFLIGHT_FAILED", "CONTAINER_", "LICENSE_"), ENVIRONMENT),
    (("P3_", "NIFTI_", "SEED_GEOMETRY", "GRID_", "RECEIPT_", "ARTIFACT_"), SCIENTIFIC_CONTRACT),
    (("RESOURCE_",), RESOURCE),
    (("SEED_", "RUN_DEADLINE", "COPYBACK_"), SCHEDULER),
    (("CONFIG_", "PROFILE_", "EXECUTION_ARGV_", "RUNTIME_MODE_", "TOOL_COMMAND_", "REPORT_"), CONFIGURATION),
    (("WORKFLOW_FAILED", "DAG_PLANNING_FAILED"), WORKFLOW),
)


def classify(code: str) -> str:
    """Failure class of a stable error code; ``unclassified`` when nothing matches."""

    entry = REGISTRY.get(code)
    if entry is not None:
        return entry.failure_class
    for prefixes, failure_class in _PREFIX_CLASSES:
        if code.startswith(prefixes):
            return failure_class
    return UNCLASSIFIED


# Infrastructure faults: the same run can be submitted again unchanged. Exit status 75 (EX_TEMPFAIL).
RETRIABLE = frozenset({"ENV_INTERPRETER_UNAVAILABLE", "ENV_STORAGE_UNAVAILABLE"})


def is_retriable(code: str) -> bool:
    """True for a fault of the infrastructure that says nothing about the data or the method."""

    return code in RETRIABLE


# Per-subject input findings that exclude that subject and let the others run. Each one is a
# measurement of the subject's own data (headers, gradient tables, sidecars). A file that is absent
# or unreadable (INPUT_MISSING, INPUT_PROVIDER_INVALID, INPUT_MATCH_*) is not in the list: a wrong
# path or a storage fault looks the same, so it still stops the run. Cohort findings are not
# per-subject and stop the run too. test_subject_skip.py holds one regression fixture per code.
SUBJECT_SKIPPABLE = frozenset({
    "INPUT_PHASE_VOLUME_MISMATCH",
    "INPUT_PHASE_GRADIENT_MISMATCH",
    "INPUT_QFORM_SFORM_CONFLICT",
    "INPUT_COUNT_MISMATCH",
    "INPUT_GRID_MISMATCH",
    "INPUT_NO_B0",
    "INPUT_NO_DIFFUSION_WEIGHTING",
    "INPUT_REVERSE_B0_ONLY",
    "INPUT_GRADIENT_TABLE_INVALID",
    "INPUT_FEW_DIRECTIONS",
    "INPUT_PHASE_ENCODING_NOT_OPPOSED",
    "INPUT_T1_NOT_3D",
})

# Exit status of a run in which no subject was left, or of a run with --fail-on-skip in which a
# subject was skipped. EX_DATAERR: the input data were unfit. Never 75 (retriable infrastructure).
EXIT_SUBJECTS_SKIPPED = 65


def is_subject_skippable(code: str) -> bool:
    """True when this finding excludes one subject instead of stopping the run."""

    return code in SUBJECT_SKIPPABLE


def must_be_registered(code: str) -> bool:
    """Blocking codes about inputs and the environment need a check and a test of their own."""

    return code.startswith(("INPUT_", "COHORT_", "ENV_"))

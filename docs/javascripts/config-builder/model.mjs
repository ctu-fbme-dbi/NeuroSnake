function clone(value) {
  return structuredClone(value);
}


export function deepMerge(base, override) {
  if (base && override && !Array.isArray(base) && !Array.isArray(override)
      && typeof base === "object" && typeof override === "object") {
    const result = clone(base);
    for (const [key, value] of Object.entries(override)) {
      result[key] = key in result ? deepMerge(result[key], value) : clone(value);
    }
    return result;
  }
  return clone(override);
}


function scalarYaml(value) {
  if (value === null) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") return String(value);
  return JSON.stringify(String(value));
}


function keyYaml(key) {
  return /^[A-Za-z_][A-Za-z0-9_-]*$/u.test(key) ? key : JSON.stringify(key);
}


function isScalar(value) {
  return value === null || typeof value !== "object";
}


function yamlLines(value, indent = 0) {
  const pad = " ".repeat(indent);
  if (Array.isArray(value)) {
    if (value.length === 0) return [`${pad}[]`];
    return value.flatMap((item) => {
      if (isScalar(item)) return [`${pad}- ${scalarYaml(item)}`];
      return [`${pad}-`, ...yamlLines(item, indent + 2)];
    });
  }
  if (value && typeof value === "object") {
    const entries = Object.entries(value).filter(([, item]) => item !== undefined);
    if (entries.length === 0) return [`${pad}{}`];
    return entries.flatMap(([key, item]) => {
      if (isScalar(item)) return [`${pad}${keyYaml(key)}: ${scalarYaml(item)}`];
      if (Array.isArray(item) && item.length === 0) return [`${pad}${keyYaml(key)}: []`];
      if (!Array.isArray(item) && Object.keys(item).length === 0) return [`${pad}${keyYaml(key)}: {}`];
      return [`${pad}${keyYaml(key)}:`, ...yamlLines(item, indent + 2)];
    });
  }
  return [`${pad}${scalarYaml(value)}`];
}


export function toYaml(value) {
  return `${yamlLines(value).join("\n")}\n`;
}


export const STEP_LABELS = [
  "Input provider",
  "Data-set overlay",
  "Analysis preset",
  "Engines",
  "Registration back end",
  "Download",
];

const REGISTRATION_BACKENDS = ["ants", "fsl", "fs"];


function exclusionAlgorithms(state, registrations) {
  const chosen = selected(state, "exclusionAlgs", REGISTRATION_BACKENDS);
  return registrations.filter((algorithm) => chosen.includes(algorithm));
}


export function isThalamusPreset(preset) {
  return String(preset).startsWith("thalamus");
}


// Engines and back ends a preset enables; the user may change them afterwards.
export function presetDefaults(templates, preset) {
  const engines = templates.combos[preset]?.WTA_tractography?.engines ?? {};
  const enabled = ["fsl", "mrtrix"].filter((name) => engines[name]?.enabled);
  const algorithms = new Set(enabled.flatMap((name) => engines[name].mask_algs ?? []));
  return {
    engines: enabled,
    registrations: REGISTRATION_BACKENDS.filter((algorithm) => algorithms.has(algorithm)),
    connectivityWeighting: isThalamusPreset(preset) ? "unit" : "path_length",
  };
}


// Acquisition defaults for a dataset overlay; the "none" choice keeps the form values.
export function datasetDefaults(dataset) {
  if (dataset === "none") return {};
  if (dataset.startsWith("hcp_preprocessed")) {
    return {
      phasePair: "LR,RL",
      readoutSource: "hcp",
      shellBehavior: "multi",
      inputProvider: "hcp_preprocessed",
    };
  }
  if (dataset.startsWith("hcp")) {
    return {
      phasePair: "LR,RL",
      readoutSource: "hcp",
      shellBehavior: "multi",
      inputProvider: "custom",
    };
  }
  return {
    phasePair: "AP,PA",
    readoutSource: "json",
    shellBehavior: "auto",
    inputProvider: "custom",
  };
}


function selected(state, name, fallback = []) {
  return Array.isArray(state[name]) ? state[name] : fallback;
}


function setDatasetValues(config, state) {
  const preprocessing = config.dwi_preprocessing ??= {};
  preprocessing.phase_pair = String(state.phasePair).split(",");
  preprocessing.rpe_mode = state.rpeMode;
  if (state.readoutSource === "hcp") {
    preprocessing.hcp_pipeline = "HCP_1200";
    preprocessing.total_readout_time = null;
  } else if (state.readoutSource === "manual") {
    preprocessing.hcp_pipeline = "";
    preprocessing.total_readout_time = Number(state.totalReadoutTime);
  } else {
    preprocessing.hcp_pipeline = "";
    preprocessing.total_readout_time = null;
  }
  if (state.shellBehavior === "auto") delete config.multishell;
  else config.multishell = state.shellBehavior === "multi";
}


function setInputValues(config, state) {
  config.input_data ??= {};
  config.input_data.processing_level = state.inputProvider === "hcp_preprocessed" ? "hcp_preprocessed" : "raw";
  config.input_layout ??= {};
  config.input_layout.mode = state.inputProvider === "bids" ? "bids" : "custom";
}


function setAnalysisValues(config, state, legacyTckgen) {
  const registrations = selected(state, "registrations", ["ants", "fsl", "fs"]);
  const engines = selected(state, "engines", ["fsl", "mrtrix"]);
  const steps = selected(state, "processingSteps", [
    "preprocess", "mask_registration", "exclusion_masks", "wta_tractography",
  ]);
  config.pipeline_settings ??= {};
  config.pipeline_settings.hemispheres = selected(state, "hemispheres", ["left", "right"]);
  if ((state.dwiBrainMask ?? "legacy") !== "legacy") {
    config.pipeline_settings.dwi_brain_mask = state.dwiBrainMask;
  }
  config.enabled_stages = [];
  if (steps.includes("preprocess")) config.enabled_stages.push("preprocess");
  if (steps.includes("mask_registration")) {
    config.enabled_stages.push(
      { seed_mni2dwi: registrations },
      { target_left_to_DWI: registrations },
      { target_right_to_DWI: registrations },
    );
  }
  if (steps.includes("exclusion_masks")) {
    config.enabled_stages.push(
      ...exclusionAlgorithms(state, registrations).map((algorithm) => `exclusion_masks_${algorithm}`),
    );
  }
  const directStages = [
    "t1_brain_ants",
    "synthstrip_validation",
    "create_midline_mask_fsl",
    "create_midline_mask_mrtrix",
    "bedpostx_gpu",
    "bedpostx_cpu",
    "multishell_fod_mrtrix",
    "singleshell_fod_mrtrix",
    "5tt_mrtrix",
    "tractography_composite_target_fsl",
    "composite_post_tract_fsl",
    "tractography_single_target_fsl",
    "single_target_post_tract_fsl",
    "tractography_composite_target_mrtrix",
    "tractography_single_target_mrtrix",
  ];
  config.enabled_stages.push(...directStages.filter((stage) => steps.includes(stage)));

  if (isThalamusPreset(state.preset)) {
    const reference = config.thalamic_nuclei_reference ??= {};
    reference.enabled = Boolean(state.thalamicReference);
    reference.implementation = "freesurfer_t1";
    reference.atlas_version = "v13";
    reference.reconstruction ??= {};
    reference.reconstruction.mode = state.thalamicReconMode ?? "run";
    reference.reconstruction.subjects_dir = String(
      state.thalamicSubjectsDir ?? "",
    ).trim();
    reference.reconstruction.subject_template = String(
      state.thalamicSubjectTemplate ?? "{subject}",
    ).trim() || "{subject}";
    reference.write_posteriors = Boolean(state.thalamicWritePosteriors);
    reference.comparison_space = "t1";
    reference.use_as_seed = false;
    const convergence = config.thalamic_convergence ??= {};
    convergence.enabled = Boolean(state.thalamicConvergence);
    convergence.mapping_file = "workflow/analyzes/configs/mappings/"
      + "freesurfer_nuclei_to_connectivity_groups.yaml";
    convergence.engines = clone(engines);
    convergence.registration_backends = clone(registrations);
    convergence.mode = "competitive";
    convergence.minimum_nucleus_voxels = 10;
    convergence.create_reduced_bundle = true;
  }
  if (!steps.includes("wta_tractography")) {
    delete config.WTA_tractography;
    delete config.connectivity_weighting;
    if (state.documentType === "full" && legacyTckgen) {
      config.tckgen = clone(legacyTckgen);
    } else {
      delete config.tckgen;
    }
    return;
  }
  config.connectivity_weighting = state.connectivityWeighting
    ?? (isThalamusPreset(state.preset) ? "unit" : "path_length");
  const tractography = config.WTA_tractography ??= { engines: {} };
  tractography.engines ??= {};
  for (const engine of ["fsl", "mrtrix"]) {
    const settings = tractography.engines[engine] ??= {};
    settings.enabled = engines.includes(engine);
    settings.mask_algs = clone(registrations);
    settings.target_types = [isThalamusPreset(state.preset) ? "single" : "composite"];
    settings.modes = [state.tractographyMode ?? "competitive"];
  }
}


export function validateConfiguration(state) {
  const errors = {};
  const steps = selected(state, "processingSteps", []);
  if (!["full", "dataset", "combo"].includes(state.documentType)) {
    errors.documentType = "Select an output type.";
  }
  if ((state.documentType === "full" || state.documentType === "combo")
      && selected(state, "hemispheres").length === 0) {
    errors.hemispheres = "Select at least one hemisphere.";
  }
  if ((state.documentType === "full" || state.documentType === "combo")
      && steps.includes("wta_tractography") && selected(state, "engines").length === 0) {
    errors.engines = "Select at least one tractography engine.";
  }
  if ((state.documentType === "full" || state.documentType === "combo")
      && !["unit", "path_length"].includes(state.connectivityWeighting)) {
    errors.connectivityWeighting = "Select unit or path-length connectivity weighting.";
  }
  if ((state.documentType === "full" || state.documentType === "combo")
      && steps.includes("wta_tractography")
      && selected(state, "engines").includes("mrtrix")
      && state.tractographyMode !== "competitive") {
    errors.tractographyMode = "The native MRtrix weighting contract requires competitive mode.";
  }
  if ((state.documentType === "full" || state.documentType === "combo")
      && steps.some((step) => ["mask_registration", "exclusion_masks", "wta_tractography"].includes(step))
      && selected(state, "registrations").length === 0) {
    errors.registrations = "Select at least one registration method.";
  }
  if (state.documentType === "dataset" && state.dataset === "none") {
    errors.dataset = "Choose a dataset overlay file.";
  }
  if (state.documentType === "full" && state.dataset !== "none") {
    const preprocessedOverlay = String(state.dataset).startsWith("hcp_preprocessed");
    if (state.inputProvider === "hcp_preprocessed" && !preprocessedOverlay) {
      errors.inputProvider = "HCP preprocessed input needs an hcp_preprocessed overlay or none.";
    }
    if (preprocessedOverlay && state.inputProvider !== "hcp_preprocessed") {
      errors.inputProvider = "This overlay needs HCP preprocessed input.";
    }
  }
  if (state.documentType === "full") {
    if (steps.length === 0) errors.processingSteps = "Select at least one processing step.";
    if (steps.includes("bedpostx_gpu") && steps.includes("bedpostx_cpu")) {
      errors.processingSteps = "Choose either GPU or CPU BedpostX, not both.";
    }
    if (steps.includes("multishell_fod_mrtrix") && steps.includes("singleshell_fod_mrtrix")) {
      errors.processingSteps = "Choose the FOD stage matching one shell behavior.";
    }
    const legacyTractography = steps.some((step) => step.startsWith("tractography_")
      || ["composite_post_tract_fsl", "single_target_post_tract_fsl"].includes(step));
    if (steps.includes("wta_tractography") && legacyTractography) {
      errors.processingSteps = "Choose WTA tractography or legacy tractography steps, not both.";
    }
    for (const name of ["inputPath", "outputPath", "masksPath", "oasisPath", "fslPath", "checkoutPath"]) {
      if (!String(state[name] ?? "").trim()) errors[name] = "Enter a path.";
    }
    if (!Number.isInteger(Number(state.threads)) || Number(state.threads) < 1) {
      errors.threads = "Enter one or more threads.";
    }
    if (steps.includes("exclusion_masks")
        && exclusionAlgorithms(state, selected(state, "registrations")).length === 0) {
      errors.exclusionAlgs = "Select at least one exclusion-mask back end that is also a registration back end.";
    }
  }
  if (state.readoutSource === "manual"
      && (!(Number(state.totalReadoutTime) > 0))) {
    errors.totalReadoutTime = "Enter a readout time greater than zero seconds.";
  }
  if ((state.documentType === "full" || state.documentType === "combo")
      && isThalamusPreset(state.preset) && state.thalamicReference
      && state.thalamicReconMode === "existing"
      && !String(state.thalamicSubjectsDir ?? "").trim()) {
    errors.thalamicSubjectsDir = "Enter the existing FreeSurfer subjects directory.";
  }
  if (isThalamusPreset(state.preset) && state.thalamicConvergence
      && !state.thalamicReference) {
    errors.thalamicConvergence = "Enable the FreeSurfer nuclei reference first.";
  }
  if (isThalamusPreset(state.preset) && state.thalamicConvergence
      && state.tractographyMode !== "competitive") {
    errors.thalamicConvergence = "Convergence analysis requires competitive WTA.";
  }
  return { errors, valid: Object.keys(errors).length === 0 };
}


export function buildConfiguration(templates, state) {
  const validation = validateConfiguration(state);
  if (!validation.valid) throw new Error("Cannot build an invalid configuration.");

  let config;
  if (state.documentType === "dataset") {
    config = clone(templates.datasets[state.dataset]);
    setDatasetValues(config, state);
  } else if (state.documentType === "combo") {
    config = clone(templates.combos[state.preset]);
    setAnalysisValues(config, state, templates.base?.tckgen);
  } else {
    config = {};
    for (const layer of [
      templates.base,
      templates.datasets[state.dataset] ?? {},
      templates.environment,
      state.includeResources ? templates.resources : {},
      templates.combos[state.preset],
    ]) config = deepMerge(config, layer);
    setDatasetValues(config, state);
    setInputValues(config, state);
    setAnalysisValues(config, state, templates.base?.tckgen);
    config.input_path = state.inputPath;
    config.output_path = state.outputPath;
    config.runtime ??= {};
    if (String(state.seedOutputPath ?? "").trim()) {
      config.runtime.seed_output_dir = String(state.seedOutputPath).trim();
    } else {
      delete config.runtime.seed_output_dir;
    }
    if (state.touchThenRun) config.runtime.touch_then_run = true;
    else delete config.runtime.touch_then_run;
    config.oasis_brain_masks_ants = state.oasisPath;
    config.fsl_templates = state.fslPath;
    config.masks.path = state.masksPath;
    config.masks.exclusion_mask_dir.path = state.exclusionPath || `${state.masksPath.replace(/\/$/u, "")}/Avoid_masks`;
    config.pipeline_settings.subjects = String(state.subjects)
      .split(/[\s,]+/u).filter(Boolean);
    config.pipeline_settings.t1_brain_extraction = state.brainExtraction;
    config.threads = Number(state.threads);
    config.probtrackx_compute = state.probtrackxCompute ?? "cpu";
    const checkout = state.checkoutPath.replace(/\/$/u, "");
    for (const [name, value] of Object.entries(config.singularity ?? {})) {
      if (typeof value === "string" && value && !value.startsWith("/") && !value.includes("://")) {
        config.singularity[name] = `${checkout}/${value.replace(/^\.\//u, "")}`;
      }
    }
  }

  const label = state.documentType === "full"
    ? "standalone configuration"
    : `${state.documentType} overlay`;
  return `# NeuroSnake ${label}; generated from the current workflow/configs templates.\n${toYaml(config)}`;
}


export function configurationFilename(state) {
  if (state.documentType === "dataset") return `${state.dataset}.yaml`;
  if (state.documentType === "combo") return `${state.preset}.yaml`;
  return `config_${state.dataset}_${state.preset}.yaml`;
}


// The file offered for download carries exactly the text shown in the preview.
export function downloadPayload(templates, state) {
  return {
    filename: configurationFilename(state),
    mediaType: "application/yaml",
    text: buildConfiguration(templates, state),
  };
}

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  STEP_LABELS,
  buildConfiguration,
  configurationFilename,
  datasetDefaults,
  deepMerge,
  downloadPayload,
  presetDefaults,
  validateConfiguration,
} from "../../docs/javascripts/config-builder/model.mjs";


const templates = JSON.parse(await readFile(
  new URL("../../docs/assets/config-builder-templates.json", import.meta.url),
));

function baseState(overrides = {}) {
  return {
    documentType: "full",
    dataset: "hcp",
    preset: "striosome_matrix",
    phasePair: "LR,RL",
    rpeMode: "all",
    readoutSource: "hcp",
    totalReadoutTime: "0.05148",
    shellBehavior: "multi",
    inputProvider: "custom",
    hemispheres: ["left", "right"],
    engines: ["fsl", "mrtrix"],
    registrations: ["ants", "fsl", "fs"],
    processingSteps: ["preprocess", "mask_registration", "exclusion_masks", "bedpostx_cpu", "wta_tractography"],
    tractographyMode: "competitive",
    connectivityWeighting: "path_length",
    inputPath: "/data/study/input",
    outputPath: "/data/study/output",
    seedOutputPath: "",
    touchThenRun: false,
    masksPath: "/data/study/Masks",
    exclusionPath: "/data/study/Masks/Avoid_masks",
    oasisPath: "/data/study/OasisBrainMasks",
    fslPath: "/data/study/FSL_standards",
    checkoutPath: "/home/tester/Github/NeuroSnake",
    subjects: "merged",
    brainExtraction: "ants",
    dwiBrainMask: "legacy",
    threads: 15,
    includeResources: true,
    ...overrides,
  };
}

const EXAMPLE = new URL("../../examples/hcp_thalamus.yaml", import.meta.url);

// PyYAML is the parser the rest of the docs tests use; the browser model only emits text.
function parseYaml(text) {
  const output = execFileSync(
    "python3",
    ["-I", "-c", "import json, sys, yaml; json.dump(yaml.safe_load(sys.stdin), sys.stdout)"],
    { input: text, encoding: "utf8" },
  );
  return JSON.parse(output);
}

const PATH_KEYS = new Set([
  "input_path", "output_path", "path", "oasis_brain_masks_ants", "fsl_templates",
  "fs_license", "env_file_setter",
]);

// Leaves of the example that are not paths; arrays are compared whole.
function nonPathLeaves(node, prefix = []) {
  if (node === null || typeof node !== "object" || Array.isArray(node)) return [[prefix, node]];
  return Object.entries(node).flatMap(([key, value]) => {
    if (PATH_KEYS.has(key)) return [];
    if (prefix.at(-1) === "singularity" && key !== "enabled") return [];
    return nonPathLeaves(value, [...prefix, key]);
  });
}

function valueAt(node, path) {
  return path.reduce((current, key) => current?.[key], node);
}

// The six generator steps for examples/hcp_thalamus.yaml, plus the Advanced
// fields that the study file sets (subject, GPU BedpostX, GPU probtrackx, exclusion back ends).
function hcpThalamusState(overrides = {}) {
  return baseState({
    ...datasetDefaults("hcp"),
    dataset: "hcp",
    ...presetDefaults(templates, "thalamus"),
    preset: "thalamus",
    subjects: "subject01",
    processingSteps: [
      "preprocess", "mask_registration", "exclusion_masks", "bedpostx_gpu", "wta_tractography",
    ],
    exclusionAlgs: ["ants", "fsl"],
    probtrackxCompute: "gpu",
    ...overrides,
  });
}


test("deep merge preserves sibling mappings and replaces lists", () => {
  assert.deepEqual(
    deepMerge({ a: { b: 1, c: [1] } }, { a: { c: [2], d: 3 } }),
    { a: { b: 1, c: [2], d: 3 } },
  );
});


test("builds one complete striatum config from current templates", () => {
  const yaml = buildConfiguration(templates, baseState());
  assert.match(yaml, /input_path: "\/data\/study\/input"/);
  assert.match(yaml, /compartments:\n\s+- "striosome"/);
  assert.match(yaml, /resources:/);
  assert.match(yaml, /phase_pair:\n\s+- "LR"\n\s+- "RL"/);
  assert.match(yaml, /fsl: "\/home\/tester\/Github\/NeuroSnake\/profiles\/containers\/neurosnake-core\.sif"/);
  assert.match(yaml, /dwi_brain_mask:\n\s+bedpostx: "ants"/);
  assert.match(yaml, /connectivity_weighting: "path_length"/);
  assert.match(yaml, /profile: "p3_native_union_stop"/);
});


test("can apply one diffusion brain-mask provider to every consumer", () => {
  const yaml = buildConfiguration(templates, baseState({
    dwiBrainMask: "synthstrip",
  }));
  assert.match(yaml, /dwi_brain_mask: "synthstrip"/);
  assert.doesNotMatch(yaml, /dwi_brain_mask:\n\s+bedpostx:/);
});


test("emits local resume settings in a complete configuration", () => {
  const yaml = buildConfiguration(templates, baseState({
    outputPath: "/data/study/output/fixed_run",
    seedOutputPath: "/data/study/output/previous_run",
    touchThenRun: true,
  }));
  assert.match(yaml, /runtime:\n\s+mode: "local"\n\s+seed_output_dir: "\/data\/study\/output\/previous_run"\n\s+touch_then_run: true/);
  assert.match(yaml, /output_path: "\/data\/study\/output\/fixed_run"/);
});


test("builds a clinical dataset overlay with automatic shell detection", () => {
  const yaml = buildConfiguration(templates, baseState({
    documentType: "dataset",
    dataset: "clinical",
    phasePair: "AP,PA",
    readoutSource: "json",
    shellBehavior: "auto",
  }));
  assert.match(yaml, /phase_pair:/);
  assert.match(yaml, /hcp_pipeline: ""/);
  assert.doesNotMatch(yaml, /multishell:/);
  assert.equal(
    configurationFilename(baseState({ documentType: "dataset", dataset: "clinical" })),
    "clinical.yaml",
  );
});


test("builds official HCP preprocessed overlays without losing import paths", () => {
  const yaml = buildConfiguration(templates, baseState({
    documentType: "dataset",
    dataset: "hcp_preprocessed_bedpostx",
  }));
  assert.match(yaml, /processing_level: "hcp_preprocessed"/);
  assert.match(yaml, /reuse_bedpostx: true/);
  assert.match(yaml, /phase_pair:\n\s+- "LR"\n\s+- "RL"/);

  const full = buildConfiguration(templates, baseState({
    dataset: "hcp_preprocessed",
    inputProvider: "hcp_preprocessed",
  }));
  assert.match(full, /staged_dir: "hcp_preprocessed"/);
  assert.match(full, /brain_mask: "nodif_brain_mask\.nii\.gz"/);
  assert.match(full, /reuse_bedpostx: false/);
});


test("builds thalamus combo and honors checkbox selections", () => {
  const yaml = buildConfiguration(templates, baseState({
    documentType: "combo",
    preset: "thalamus",
    connectivityWeighting: "unit",
    hemispheres: ["left"],
    engines: ["mrtrix"],
    registrations: ["ants"],
  }));
  assert.match(yaml, /compartments:\n\s+- "thalamus"/);
  assert.match(yaml, /hemispheres:\n\s+- "left"/);
  assert.match(yaml, /fsl:\n\s+enabled: false/);
  assert.match(yaml, /mrtrix:\n\s+enabled: true/);
  assert.match(yaml, /connectivity_weighting: "unit"/);
});


test("complete config emits only the selected processing steps", () => {
  const yaml = buildConfiguration(templates, baseState({
    processingSteps: ["preprocess", "bedpostx_cpu", "create_midline_mask_fsl"],
    engines: [],
    registrations: [],
  }));
  assert.match(yaml, /enabled_stages:\n\s+- "preprocess"\n\s+- "create_midline_mask_fsl"\n\s+- "bedpostx_cpu"/);
  assert.doesNotMatch(yaml, /enabled_stages:[\s\S]*seed_mni2dwi/);
  assert.doesNotMatch(yaml, /WTA_tractography/);
  assert.doesNotMatch(yaml, /connectivity_weighting/);
  assert.match(yaml, /tckgen:\n\s+profile: "legacy_act"/);
  assert.doesNotMatch(yaml, /profile: "p3_native_union_stop"/);
});


test("requires paths and at least one analysis selection", () => {
  const result = validateConfiguration(baseState({ inputPath: "", engines: [] }));
  assert.ok(result.errors.inputPath);
  assert.ok(result.errors.engines);
});


test("rejects mutually exclusive standalone processing steps", () => {
  const result = validateConfiguration(baseState({
    processingSteps: ["bedpostx_gpu", "bedpostx_cpu"],
  }));
  assert.ok(result.errors.processingSteps);
});


test("rejects independent native MRtrix weighting", () => {
  const result = validateConfiguration(baseState({
    tractographyMode: "independent",
  }));
  assert.match(result.errors.tractographyMode, /requires competitive mode/);
});


test("steps are offered in the documented order", () => {
  assert.deepEqual(STEP_LABELS, [
    "Input provider",
    "Data-set overlay",
    "Analysis preset",
    "Engines",
    "Registration back end",
    "Download",
  ]);
});


test("step 1 input provider sets the input layout and processing level", () => {
  const bids = buildConfiguration(templates, baseState({ inputProvider: "bids" }));
  assert.match(bids, /input_layout:\n\s+mode: "bids"/);
  assert.match(bids, /processing_level: "raw"/);

  const preprocessed = buildConfiguration(templates, baseState({
    dataset: "hcp_preprocessed",
    inputProvider: "hcp_preprocessed",
  }));
  assert.match(preprocessed, /processing_level: "hcp_preprocessed"/);
  assert.match(preprocessed, /input_layout:\n\s+mode: "custom"/);
});


test("step 1 rejects a provider that does not match the HCP preprocessed overlay", () => {
  const mismatch = validateConfiguration(baseState({
    dataset: "hcp_preprocessed",
    inputProvider: "custom",
  }));
  assert.ok(mismatch.errors.inputProvider);

  const missing = validateConfiguration(baseState({
    dataset: "hcp",
    inputProvider: "hcp_preprocessed",
  }));
  assert.ok(missing.errors.inputProvider);
});


test("step 2 dataset choice selects the overlay file", () => {
  const minimal = buildConfiguration(templates, baseState({
    dataset: "hcp_dir95",
    readoutSource: "json",
  }));
  assert.match(minimal, /lr_stem: "LR_dir95"/);
  assert.match(minimal, /hcp_pipeline: ""/);
});


test("step 2 none starts from no dataset overlay", () => {
  const yaml = buildConfiguration(templates, baseState({
    dataset: "none",
    readoutSource: "json",
    shellBehavior: "auto",
  }));
  assert.doesNotMatch(yaml, /eddy_mem_mb: 42000/);
  assert.doesNotMatch(yaml, /lr_stem: "LR_dir95"/);
  assert.match(yaml, /processing_level: "raw"/);
  assert.doesNotMatch(yaml, /^multishell:/m);
});


test("step 2 none cannot be saved as a dataset overlay", () => {
  const result = validateConfiguration(baseState({
    documentType: "dataset",
    dataset: "none",
  }));
  assert.ok(result.errors.dataset);
});


test("dataset choice sets acquisition defaults, none keeps the form values", () => {
  assert.deepEqual(datasetDefaults("hcp_preprocessed"), {
    phasePair: "LR,RL",
    readoutSource: "hcp",
    shellBehavior: "multi",
    inputProvider: "hcp_preprocessed",
  });
  assert.deepEqual(datasetDefaults("clinical"), {
    phasePair: "AP,PA",
    readoutSource: "json",
    shellBehavior: "auto",
    inputProvider: "custom",
  });
  assert.deepEqual(datasetDefaults("none"), {});
});


test("step 3 preset selects the file under combos or defaults", () => {
  const waugh = buildConfiguration(templates, baseState({
    documentType: "combo",
    preset: "striosome_matrix_waugh",
  }));
  assert.match(waugh, /compartment_quant:/);

  const fslOnly = buildConfiguration(templates, baseState({
    documentType: "combo",
    preset: "thalamus_fsl_only",
    ...presetDefaults(templates, "thalamus_fsl_only"),
  }));
  assert.match(fslOnly, /fsl:\n\s+enabled: true/);
  assert.match(fslOnly, /mrtrix:\n\s+enabled: false/);
});


test("step 3 preset sets engines, back ends and weighting", () => {
  assert.deepEqual(presetDefaults(templates, "thalamus"), {
    engines: ["fsl", "mrtrix"],
    registrations: ["ants", "fsl", "fs"],
    connectivityWeighting: "unit",
  });
  assert.deepEqual(presetDefaults(templates, "thalamus_fsl_only_ants_fsl"), {
    engines: ["fsl"],
    registrations: ["ants", "fsl"],
    connectivityWeighting: "unit",
  });
  assert.equal(presetDefaults(templates, "striosome_matrix").connectivityWeighting, "path_length");
});


test("step 4 engines change is shown in the YAML after a preset", () => {
  const yaml = buildConfiguration(templates, baseState({
    documentType: "combo",
    preset: "thalamus",
    connectivityWeighting: "unit",
    engines: ["fsl"],
  }));
  assert.match(yaml, /fsl:\n\s+enabled: true/);
  assert.match(yaml, /mrtrix:\n\s+enabled: false/);
});


test("step 5 back-end change is shown in the stages and tractography", () => {
  const yaml = buildConfiguration(templates, baseState({
    documentType: "combo",
    preset: "thalamus",
    connectivityWeighting: "unit",
    registrations: ["ants"],
  }));
  assert.match(yaml, /seed_mni2dwi:\n\s+- "ants"\n/);
  assert.match(yaml, /mask_algs:\n\s+- "ants"\n/);
  assert.doesNotMatch(yaml, /- "fs"/);
});


test("download payload is the same text as the preview", () => {
  const state = baseState();
  const payload = downloadPayload(templates, state);
  assert.equal(payload.text, buildConfiguration(templates, state));
  assert.equal(payload.filename, "config_hcp_striosome_matrix.yaml");
  assert.equal(payload.mediaType, "application/yaml");
});


test("download payload uses the combo filename for analysis overlays", () => {
  const payload = downloadPayload(templates, baseState({
    documentType: "combo",
    preset: "thalamus",
    connectivityWeighting: "unit",
  }));
  assert.equal(payload.filename, "thalamus.yaml");
  assert.match(payload.text, /^# NeuroSnake combo overlay;/);
});


test("configuration filenames follow the selected preset", () => {
  assert.equal(
    configurationFilename(baseState({ documentType: "combo", preset: "striosome_matrix_waugh" })),
    "striosome_matrix_waugh.yaml",
  );
});


test("the six generator steps produce the human example study file", async () => {
  const example = parseYaml(await readFile(EXAMPLE, "utf8"));
  const generated = parseYaml(buildConfiguration(templates, hcpThalamusState()));
  const leaves = nonPathLeaves(example);
  assert.ok(leaves.length >= 4, "the example must expose its non-path keys");
  for (const [path, expected] of leaves) {
    const actual = valueAt(generated, path);
    const name = path.join(".");
    if (name === "enabled_stages") {
      // Membership decides which rules run (NeuroSnake.smk tests `in ENABLED`), so order is not compared.
      const sortKey = (item) => JSON.stringify(item);
      assert.deepEqual([...actual].map(sortKey).sort(), [...expected].map(sortKey).sort(), name);
    } else {
      assert.deepEqual(actual, expected, name);
    }
  }
});


test("exclusion-mask back ends can drop one registration method", () => {
  const yaml = buildConfiguration(templates, hcpThalamusState({
    exclusionAlgs: ["ants"],
  }));
  const stages = parseYaml(yaml).enabled_stages;
  assert.ok(stages.includes("exclusion_masks_ants"));
  assert.ok(!stages.includes("exclusion_masks_fsl"));
  assert.ok(!stages.includes("exclusion_masks_fs"));
  assert.ok(stages.some((item) => typeof item === "object" && item.seed_mni2dwi?.includes("fs")));
});


test("exclusion-mask back ends must not be empty when exclusion masks are enabled", () => {
  const result = validateConfiguration(hcpThalamusState({ exclusionAlgs: [] }));
  assert.ok(result.errors.exclusionAlgs);
});


test("probtrackx compute defaults to CPU and writes the GPU choice", () => {
  assert.match(
    buildConfiguration(templates, baseState({ probtrackxCompute: "cpu" })),
    /^probtrackx_compute: "cpu"$/m,
  );
  assert.match(
    buildConfiguration(templates, hcpThalamusState()),
    /^probtrackx_compute: "gpu"$/m,
  );
});

import {
  STEP_LABELS,
  buildConfiguration,
  configurationFilename,
  datasetDefaults,
  downloadPayload,
  isThalamusPreset,
  presetDefaults,
  validateConfiguration,
} from "./model.mjs";


const DATASET_LABELS = {
  clinical: "Generic clinical · AP/PA",
  hcp: "HCP · raw/merged",
  hcp_dir95: "HCP · single run dir95",
  hcp_dir96: "HCP · single run dir96",
  hcp_dir97: "HCP · single run dir97",
  hcp_preprocessed: "HCP · official preprocessed DWI",
  hcp_preprocessed_bedpostx: "HCP · preprocessed DWI + BedpostX",
};

const PRESET_LABELS = {
  striosome_matrix: "Striosome/matrix · composite targets",
  striosome_matrix_waugh: "Striosome/matrix · Waugh 2022 quantitative",
  thalamus: "Thalamus · cortical targets",
  thalamus_fsl_only: "Thalamus · FSL only",
  thalamus_fsl_only_ants_fsl: "Thalamus · FSL only, ANTs and FSL back ends",
};


function element(tag, attributes = {}, text = "") {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (value === false || value == null) continue;
    if (value === true) node.setAttribute(name, "");
    else node.setAttribute(name, String(value));
  }
  if (text) node.textContent = text;
  return node;
}


function infoButton(label, help, helpNode) {
  const button = element("button", {
    type: "button",
    class: "neurosnake-builder-info",
    "aria-expanded": "false",
    "aria-controls": helpNode.id,
    "aria-label": `Information about ${label}`,
  }, "ⓘ");
  button.addEventListener("click", () => {
    const open = button.getAttribute("aria-expanded") === "true";
    button.setAttribute("aria-expanded", String(!open));
    helpNode.hidden = open;
  });
  return button;
}


function fieldShell(id, label, help) {
  const wrapper = element("div", { class: "neurosnake-builder-field" });
  wrapper.dataset.configField = id;
  const heading = element("div", { class: "neurosnake-builder-field-heading" });
  const helpNode = element("div", {
    id: `neurosnake-config-${id}-help`,
    class: "neurosnake-builder-help",
    hidden: true,
  }, help);
  heading.append(
    element("label", { for: `neurosnake-config-${id}` }, label),
    infoButton(label, help, helpNode),
  );
  const error = element("div", { class: "neurosnake-builder-field-error", role: "alert", hidden: true });
  wrapper.append(heading);
  return { wrapper, helpNode, error };
}


function addSelect(container, nodes, state, id, label, help, options, onChange) {
  const shell = fieldShell(id, label, help);
  const input = element("select", { id: `neurosnake-config-${id}`, "aria-describedby": shell.helpNode.id });
  for (const [value, text] of options) input.append(element("option", { value }, text));
  input.value = state[id];
  input.addEventListener("change", () => {
    state[id] = input.value;
    onChange(id);
  });
  shell.wrapper.append(input, shell.helpNode, shell.error);
  container.append(shell.wrapper);
  nodes.set(id, { ...shell, input });
}


function addInput(container, nodes, state, id, label, help, options, onChange) {
  const shell = fieldShell(id, label, help);
  const input = element("input", {
    id: `neurosnake-config-${id}`,
    type: options.type ?? "text",
    placeholder: options.placeholder,
    min: options.min,
    step: options.step,
    "aria-describedby": shell.helpNode.id,
  });
  input.value = state[id];
  input.addEventListener("input", () => {
    state[id] = input.value;
    onChange(id);
  });
  shell.wrapper.append(input, shell.helpNode, shell.error);
  container.append(shell.wrapper);
  nodes.set(id, { ...shell, input });
}


function addToggle(container, nodes, state, id, label, help, onChange, choiceText = "Include in generated YAML") {
  const shell = fieldShell(id, label, help);
  const choice = element("label", { class: "neurosnake-builder-toggle" });
  const input = element("input", { id: `neurosnake-config-${id}`, type: "checkbox" });
  input.checked = state[id];
  input.addEventListener("change", () => {
    state[id] = input.checked;
    onChange(id);
  });
  choice.append(input, element("span", {}, choiceText));
  shell.wrapper.append(choice, shell.helpNode, shell.error);
  container.append(shell.wrapper);
  nodes.set(id, { ...shell, input });
}


function addCheckboxGroup(container, nodes, state, id, label, help, options, onChange) {
  const shell = fieldShell(id, label, help);
  const group = element("div", { id: `neurosnake-config-${id}`, class: "neurosnake-builder-checkboxes" });
  for (const [value, text] of options) {
    const choice = element("label");
    const input = element("input", { type: "checkbox", value });
    input.checked = state[id].includes(value);
    input.addEventListener("change", () => {
      state[id] = [...group.querySelectorAll("input:checked")].map((item) => item.value);
      onChange(id);
    });
    choice.append(input, element("span", {}, text));
    group.append(choice);
  }
  shell.wrapper.append(group, shell.helpNode, shell.error);
  container.append(shell.wrapper);
  nodes.set(id, { ...shell, input: group });
}


function stepSection(number) {
  const section = element("section", {
    class: "neurosnake-builder-section neurosnake-builder-step",
    "data-step": String(number),
  });
  section.append(element("h3", { class: "neurosnake-builder-step-title" }, `${number}. ${STEP_LABELS[number - 1]}`));
  const grid = element("div", { class: "neurosnake-builder-grid" });
  section.append(grid);
  return { section, grid };
}


async function copyText(value, code) {
  if (navigator.clipboard?.writeText) return navigator.clipboard.writeText(value);
  const range = document.createRange();
  range.selectNodeContents(code);
  const selection = window.getSelection();
  selection.removeAllRanges();
  selection.addRange(range);
  const copied = document.execCommand("copy");
  selection.removeAllRanges();
  if (!copied) throw new Error("Browser denied clipboard access.");
}


function downloadFile(text, filename, mediaType) {
  const url = URL.createObjectURL(new Blob([text], { type: mediaType }));
  const link = element("a", { href: url, download: filename });
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}


export async function initializeConfigBuilder(root) {
  if (!root || root.dataset.initialized === "true") return;
  root.dataset.initialized = "true";
  let templates;
  try {
    const response = await fetch(new URL(root.dataset.templatesUrl, document.baseURI));
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    templates = await response.json();
  } catch (error) {
    root.append(element("p", { class: "neurosnake-builder-error", role: "alert" },
      `The configuration templates could not be loaded: ${error.message}`));
    return;
  }

  const environment = templates.environment;
  const state = {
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
    processingSteps: [
      "preprocess",
      "mask_registration",
      "exclusion_masks",
      "bedpostx_cpu",
      "wta_tractography",
    ],
    tractographyMode: "competitive",
    connectivityWeighting: "path_length",
    exclusionAlgs: ["ants", "fsl", "fs"],
    probtrackxCompute: "cpu",
    thalamicReference: false,
    thalamicReconMode: "run",
    thalamicSubjectsDir: "",
    thalamicSubjectTemplate: "{subject}",
    thalamicWritePosteriors: false,
    thalamicConvergence: false,
    inputPath: environment.input_path,
    outputPath: environment.output_path,
    seedOutputPath: "",
    touchThenRun: false,
    masksPath: environment.masks.path,
    exclusionPath: environment.masks.exclusion_mask_dir.path,
    oasisPath: environment.oasis_brain_masks_ants,
    fslPath: environment.fsl_templates,
    checkoutPath: "/home/user/NeuroSnake",
    subjects: "sub-01",
    brainExtraction: "ants",
    dwiBrainMask: "legacy",
    threads: templates.base.threads,
    includeResources: true,
  };
  const nodes = new Map();

  const typeGroup = element("fieldset", { class: "neurosnake-builder-targets neurosnake-config-types" });
  typeGroup.append(element("legend", {}, "What do you want to create?"));
  const types = [
    ["full", "Complete configuration", "One standalone YAML for Local WSL or CONFIG_FILE on HPC."],
    ["dataset", "Dataset section", "A small datasets/*.yaml overlay describing acquisition properties."],
    ["combo", "Analysis combo", "A combos/*.yaml overlay describing masks, stages, and tractography."],
  ];
  for (const [value, label, description] of types) {
    const choice = element("label", { class: "neurosnake-builder-target" });
    const radio = element("input", { type: "radio", name: "neurosnake-config-type", value });
    radio.checked = value === state.documentType;
    radio.addEventListener("change", () => {
      if (!radio.checked) return;
      state.documentType = value;
      render();
    });
    const text = element("span");
    text.append(element("strong", {}, label), element("small", {}, description));
    choice.append(radio, text);
    typeGroup.append(choice);
  }

  const form = element("div");
  const messages = element("div", { class: "neurosnake-builder-error", role: "alert", hidden: true });
  const output = element("section", { class: "neurosnake-builder-output" });
  const outputHeading = element("div", { class: "neurosnake-builder-output-heading" });
  const filename = element("code", { class: "neurosnake-builder-filename" });
  outputHeading.append(element("h3", { class: "neurosnake-builder-step-title" }, `6. ${STEP_LABELS[5]}`), filename);
  const pre = element("pre", { class: "neurosnake-builder-command neurosnake-builder-yaml" });
  const code = element("code");
  pre.append(code);
  const copy = element("button", { type: "button", class: "neurosnake-builder-copy" }, "Copy YAML");
  const download = element("button", { type: "button", class: "neurosnake-builder-secondary" }, "Save YAML file");
  const status = element("span", { class: "neurosnake-builder-copy-status", role: "status", "aria-live": "polite" });
  copy.addEventListener("click", async () => {
    try {
      await copyText(code.textContent, code);
      status.textContent = "YAML copied.";
    } catch (error) {
      status.textContent = `Copy failed: ${error.message}`;
    }
  });
  download.addEventListener("click", () => {
    const payload = downloadPayload(templates, state);
    downloadFile(payload.text, payload.filename, payload.mediaType);
  });
  output.append(outputHeading, pre, copy, download, status);
  root.replaceChildren(typeGroup, form, messages, output);

  const datasetOptions = [
    ...Object.keys(templates.datasets).map((name) => [name, DATASET_LABELS[name] ?? name]),
    ["none", "None · no dataset overlay"],
  ];
  const presetOptions = Object.keys(templates.combos)
    .map((name) => [name, PRESET_LABELS[name] ?? name]);

  function refreshOutput() {
    const validation = validateConfiguration(state);
    for (const [id, item] of nodes) {
      const message = validation.errors[id] ?? "";
      item.error.textContent = message;
      item.error.hidden = !message;
      item.input.setAttribute("aria-invalid", String(Boolean(message)));
    }
    messages.textContent = validation.valid ? "" : "Correct the highlighted settings before using the YAML.";
    messages.hidden = validation.valid;
    copy.disabled = !validation.valid;
    download.disabled = !validation.valid;
    filename.textContent = configurationFilename(state);
    code.textContent = validation.valid
      ? buildConfiguration(templates, state)
      : "YAML unavailable until the form is valid.";
    status.textContent = "";
  }

  function render() {
    form.replaceChildren();
    nodes.clear();
    const update = (id) => {
      if (id === "dataset") {
        Object.assign(state, datasetDefaults(state.dataset));
        render();
        return;
      }
      if (id === "preset") {
        Object.assign(state, presetDefaults(templates, state.preset));
        render();
        return;
      }
      if (id === "thalamicReference" && !state.thalamicReference) {
        state.thalamicConvergence = false;
      }
      if (["readoutSource", "thalamicReference", "thalamicReconMode"].includes(id)) render();
      else refreshOutput();
    };

    if (state.documentType === "full") {
      const step = stepSection(1);
      addSelect(step.grid, nodes, state, "inputProvider", "Input provider",
        "Custom reads the stems configured under input_layout.custom, for clinical and raw HCP inputs. BIDS uses exact PyBIDS entity queries and rejects ambiguous matches. HCP preprocessed reads the staged official products and needs an hcp_preprocessed overlay or none.",
        [["custom", "Custom / clinical / raw HCP"],
          ["bids", "Optional BIDS layout"],
          ["hcp_preprocessed", "HCP official preprocessed DWI"]], update);
      form.append(step.section);
    }

    if (state.documentType !== "combo") {
      const step = stepSection(2);
      addSelect(step.grid, nodes, state, "dataset", "Data-set overlay",
        "Starts from the matching file under workflow/configs/datasets, which sets the acquisition properties. None writes no dataset overlay; the acquisition fields under Advanced then apply.",
        datasetOptions, update);
      form.append(step.section);
    }

    if (state.documentType !== "dataset") {
      const step = stepSection(3);
      addSelect(step.grid, nodes, state, "preset", "Analysis preset",
        "Starts from the matching combo or default under workflow/configs. Choosing a preset sets the engines and registration back ends below; you can change them afterwards.",
        presetOptions, update);
      form.append(step.section);
    }

    if (state.documentType !== "dataset") {
      const engines = stepSection(4);
      addCheckboxGroup(engines.grid, nodes, state, "engines", "Engines",
        "Used when WTA tractography is selected. FSL uses probtrackx; MRtrix uses streamline tractography. Select both for independent results to compare.",
        [["fsl", "FSL probtrackx"], ["mrtrix", "MRtrix"]], update);
      form.append(engines.section);

      const registrations = stepSection(5);
      addCheckboxGroup(registrations.grid, nodes, state, "registrations", "Registration back end",
        "These methods transform seed, target, and exclusion masks into diffusion space. ANTs is a strong default; FSL and FreeSurfer add comparison paths.",
        [["ants", "ANTs"], ["fsl", "FSL"], ["fs", "FreeSurfer / SynthMorph"]], update);
      form.append(registrations.section);
    }

    const advanced = element("details", { class: "neurosnake-builder-advanced" });
    advanced.append(element("summary", {}, "Advanced"));

    if (state.documentType !== "combo") {
      const acquisition = element("details", { class: "neurosnake-builder-advanced", open: true });
      acquisition.append(element("summary", {}, "Dataset and acquisition"));
      const grid = element("div", { class: "neurosnake-builder-grid" });
      acquisition.append(grid);
      addSelect(grid, nodes, state, "phasePair", "Phase-encoding pair",
        "The first direction is the primary diffusion acquisition. Choose the pair that matches the filenames and JSON/b-vector sidecars in each subject's input directory.",
        [["AP,PA", "AP then PA"], ["PA,AP", "PA then AP"], ["LR,RL", "LR then RL"], ["RL,LR", "RL then LR"]], update);
      addSelect(grid, nodes, state, "rpeMode", "Reverse phase-encoding mode",
        "Use all when both acquisitions contain the same diffusion directions. Use split when diffusion directions are divided between the two acquisitions.",
        [["all", "All · matching diffusion directions"], ["split", "Split · directions divided between files"]], update);
      addSelect(grid, nodes, state, "shellBehavior", "Diffusion shells",
        "Auto removes the multishell key so NeuroSnake detects shell count from b-values. Force a value only when the dataset is homogeneous and known in advance.",
        [["auto", "Auto-detect from b-values"], ["multi", "Multishell"], ["single", "Single-shell"]], update);
      addSelect(grid, nodes, state, "readoutSource", "Readout-time source",
        "HCP preset resolves the known HCP_1200 value. JSON reads TotalReadoutTime from sidecars. Manual writes one explicit value for every subject.",
        [["hcp", "HCP_1200 preset"], ["json", "DWI JSON sidecars"], ["manual", "One manual value"]], update);
      if (state.readoutSource === "manual") {
        addInput(grid, nodes, state, "totalReadoutTime", "Total readout time in seconds",
          "Positive value passed to preprocessing when JSON sidecars do not provide TotalReadoutTime.",
          { type: "number", min: "0", step: "any", placeholder: "0.05148" }, update);
      }
      advanced.append(acquisition);
    }

    if (state.documentType !== "dataset") {
      const analysis = element("details", { class: "neurosnake-builder-advanced", open: true });
      analysis.append(element("summary", {}, "Analysis and tractography"));
      const grid = element("div", { class: "neurosnake-builder-grid" });
      analysis.append(grid);
      addCheckboxGroup(grid, nodes, state, "hemispheres", "Hemispheres",
        "Select the sides to process. Both is the normal full analysis; one side is useful for testing or a unilateral dataset.",
        [["left", "Left"], ["right", "Right"]], update);
      addSelect(grid, nodes, state, "tractographyMode", "Target competition",
        "Competitive assigns each seed voxel according to its strongest target family. Independent keeps each target result separate.",
        [["competitive", "Competitive WTA"], ["independent", "Independent targets"]], update);
      addSelect(grid, nodes, state, "connectivityWeighting", "Connectivity weighting",
        "Unit gives each successful sample or first target hit one contribution and is the thalamus primary estimand. MRtrix divides by configured seed attempts, so rejected/no-hit attempts contribute zero. Path length applies ProbtrackX --pd and uses the same denominator for MRtrix first-hit arc length; it is retained for striosome/matrix. Output paths and manifests record the selection.",
        [["unit", "Unit contribution · thalamus"], ["path_length", "Path-length contribution · striosome/matrix"]], update);
      if (isThalamusPreset(state.preset)) {
        addToggle(grid, nodes, state, "thalamicReference", "FreeSurfer nuclei reference",
          "Adds an independent T1-only FreeSurfer v13 thalamic-nuclei segmentation. It is kept separate from tractography masks and is disabled by default.", update,
          "Generate the T1-only structural reference");
        if (state.thalamicReference) {
          addSelect(grid, nodes, state, "thalamicReconMode", "FreeSurfer reconstruction",
            "Run creates a private recon-all result from the pipeline T1. Existing stages only aseg, norm, wmparc, and talairach from a read-only subject directory.",
            [["run", "Run private recon-all"], ["existing", "Use existing reconstruction"]], update);
          if (state.thalamicReconMode === "existing") {
            addInput(grid, nodes, state, "thalamicSubjectsDir", "Existing FreeSurfer subjects directory",
              "Absolute path, or a path relative to input_path, containing the source FreeSurfer subjects.",
              { placeholder: "/data/freesurfer/subjects" }, update);
            addInput(grid, nodes, state, "thalamicSubjectTemplate", "Existing subject name template",
              "Maps each NeuroSnake subject identifier to its FreeSurfer directory. Keep {subject} when the names match.",
              { placeholder: "{subject}" }, update);
          }
          addToggle(grid, nodes, state, "thalamicWritePosteriors", "FreeSurfer posterior maps",
            "Requests per-nucleus posterior MGZ files. These are scientifically useful but substantially increase retained output size.", update,
            "Retain per-nucleus posterior maps");
          addToggle(grid, nodes, state, "thalamicConvergence", "Structural-connectivity convergence",
            "Runs the nucleus probability-profile and grouped-overlap analysis for the selected engines and registration methods.", update,
            "Generate convergence metrics and disagreement maps");
        }
      }
      advanced.append(analysis);
    }

    if (state.documentType === "full") {
      const stages = element("details", { class: "neurosnake-builder-advanced", open: true });
      stages.append(element("summary", {}, "Processing steps"));
      const grid = element("div", { class: "neurosnake-builder-grid" });
      stages.append(grid);
      addCheckboxGroup(grid, nodes, state, "processingSteps", "Enabled pipeline steps",
        "These choices write enabled_stages using the exact rule names understood by NeuroSnake. Registration and exclusion choices expand across the registration methods selected above. WTA tractography is configured through the engine selector and automatically pulls its required dependencies.",
        [
          ["preprocess", "DWI preprocessing (preprocess)"],
          ["mask_registration", "Seed and target registration"],
          ["exclusion_masks", "Exclusion-mask registration"],
          ["t1_brain_ants", "ANTs T1 brain extraction target (t1_brain_ants)"],
          ["synthstrip_validation", "SynthStrip validation (synthstrip_validation)"],
          ["create_midline_mask_fsl", "FSL midline mask (create_midline_mask_fsl)"],
          ["create_midline_mask_mrtrix", "MRtrix midline mask (create_midline_mask_mrtrix)"],
          ["bedpostx_gpu", "GPU BedpostX (bedpostx_gpu)"],
          ["bedpostx_cpu", "CPU BedpostX (bedpostx_cpu)"],
          ["multishell_fod_mrtrix", "Multishell MRtrix FOD (multishell_fod_mrtrix)"],
          ["singleshell_fod_mrtrix", "Single-shell MRtrix FOD (singleshell_fod_mrtrix)"],
          ["5tt_mrtrix", "MRtrix 5TT segmentation (5tt_mrtrix)"],
          ["wta_tractography", "WTA tractography with selected engines"],
          ["tractography_composite_target_fsl", "Legacy FSL composite tractography"],
          ["composite_post_tract_fsl", "Legacy FSL composite post-processing"],
          ["tractography_single_target_fsl", "Legacy FSL single-target tractography"],
          ["single_target_post_tract_fsl", "Legacy FSL single-target post-processing"],
          ["tractography_composite_target_mrtrix", "Legacy MRtrix composite tractography"],
          ["tractography_single_target_mrtrix", "Legacy MRtrix single-target tractography"],
        ], update);
      nodes.get("processingSteps").wrapper.classList.add("neurosnake-builder-field-wide");
      addCheckboxGroup(grid, nodes, state, "exclusionAlgs", "Exclusion-mask back ends",
        "Registration back ends whose exclusion masks get an exclusion_masks stage. Start from the registration back ends and drop one to match a study file; the choice cannot add a back end that is not registered.",
        [["ants", "ANTs"], ["fsl", "FSL"], ["fs", "FreeSurfer / SynthMorph"]], update);
      addSelect(grid, nodes, state, "probtrackxCompute", "FSL probtrackx compute",
        "CPU runs probtrackx2. GPU runs probtrackx2_gpu, and the run needs a GPU profile. Written as probtrackx_compute.",
        [["cpu", "CPU · probtrackx2"], ["gpu", "GPU · probtrackx2_gpu"]], update);
      advanced.append(stages);
    }

    if (state.documentType === "full") {
      const local = element("details", { class: "neurosnake-builder-advanced", open: true });
      local.append(element("summary", {}, "Standalone paths and runtime"));
      const grid = element("div", { class: "neurosnake-builder-grid" });
      local.append(grid);
      addInput(grid, nodes, state, "inputPath", "Input root", "Root containing the subject directories consumed by NeuroSnake.", { placeholder: "/data/study/input" }, update);
      addInput(grid, nodes, state, "outputPath", "Output root", "Destination for subject outputs. Use a new directory for each experiment to avoid mixing runs.", { placeholder: "/data/study/output/run_name" }, update);
      addInput(grid, nodes, state, "seedOutputPath", "Previous output tree to resume", "Optional previous subject-output tree copied into the output root by start_neurosnake.sh before execution. Keep the previous and destination paths separate to preserve the original run.", { placeholder: "/data/study/output/previous_run" }, update);
      addToggle(grid, nodes, state, "touchThenRun", "Resume after reconciling timestamps", "Writes runtime.touch_then_run. The launcher first marks existing or seeded outputs current, then executes only missing work using mtime-only rerun triggers.", update, "Touch existing outputs, then execute missing work");
      addInput(grid, nodes, state, "subjects", "Subject identifiers", "Space- or comma-separated subject directory names for a standalone local run.", { placeholder: "merged or subject01 subject02" }, update);
      addInput(grid, nodes, state, "masksPath", "Masks root", "Root for the preset's relative seed and target mask paths.", { placeholder: "/data/study/Masks" }, update);
      addInput(grid, nodes, state, "exclusionPath", "Exclusion masks directory", "Directory containing avoid masks. Leave empty to use Avoid_masks under the masks root.", { placeholder: "/data/study/Masks/Avoid_masks" }, update);
      addInput(grid, nodes, state, "oasisPath", "OASIS atlas directory", "OASIS-TRT-20 atlas files used for ANTs brain extraction.", { placeholder: "/data/study/OasisBrainMasks" }, update);
      addInput(grid, nodes, state, "fslPath", "FSL standards directory", "Directory containing MNI152 standard templates used by FSL registration.", { placeholder: "/data/study/FSL_standards" }, update);
      addInput(grid, nodes, state, "checkoutPath", "NeuroSnake checkout directory", "Absolute host path to this repository. Container image paths and the environment setup script are resolved below this directory.", { placeholder: "/home/user/NeuroSnake" }, update);
      addSelect(grid, nodes, state, "brainExtraction", "T1 brain extraction", "ANTs is the established default. SynthStrip uses its container; FSL uses the FSL extraction path.", [["ants", "ANTs"], ["synthstrip", "SynthStrip"], ["fsl", "FSL"]], update);
      addSelect(grid, nodes, state, "dwiBrainMask", "Diffusion brain mask", "The historical mapping preserves prior results. Selecting one provider applies it to BedpostX, FSL tractography, and quantification.", [["legacy", "Historical per-consumer mapping"], ["synthstrip", "FreeSurfer SynthStrip"], ["ants", "T1 mask projected with ANTs"], ["fsl", "FSL BET / supplied HCP mask"]], update);
      addInput(grid, nodes, state, "threads", "Default thread budget", "Top-level thread count used by rules that do not define a more specific resource value.", { type: "number", min: "1", step: "1" }, update);
      addToggle(grid, nodes, state, "includeResources", "Include rule resource profiles", "Adds the complete current resources.yaml section. Disable it for a shorter config that relies on Snakemake/profile defaults.", update);
      advanced.append(local);
    }
    form.append(advanced);
    refreshOutput();
  }

  render();
}


function initializePage() {
  initializeConfigBuilder(document.querySelector("#neurosnake-config-builder"));
}


if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initializePage, { once: true });
else initializePage();
if (globalThis.document$?.subscribe) globalThis.document$.subscribe(initializePage);

import {
  buildCommand,
  conditionMatches,
  fieldsForTarget,
  resolveDefault,
  validateState,
} from "./model.mjs";


function element(tag, attributes = {}, text = "") {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (value === false || value == null) continue;
    if (value === true) {
      node.setAttribute(name, "");
    } else {
      node.setAttribute(name, String(value));
    }
  }
  if (text) node.textContent = text;
  return node;
}


function fieldOptions(schema, field) {
  return field.choiceSet
    ? schema.choices[field.choiceSet]
    : (field.options ?? []);
}


function displayedValue(field, state) {
  if (Object.hasOwn(state.values, field.id)) {
    return state.values[field.id];
  }
  return resolveDefault(field);
}


function isFieldVisible(field, state) {
  return conditionMatches(field.visibleWhen, state);
}


function createInput(schema, field, state) {
  const id = `neurosnake-builder-${field.id}`;
  let input;
  if (field.control === "select") {
    input = element("select", { id });
    for (const option of fieldOptions(schema, field)) {
      input.append(element("option", { value: option.value }, option.label));
    }
    input.value = String(displayedValue(field, state) ?? "");
  } else {
    const type = field.control === "checkbox"
      ? "checkbox"
      : field.control === "number" ? "number" : "text";
    input = element("input", { id, type });
    if (type === "checkbox") {
      input.checked = Boolean(displayedValue(field, state));
    } else {
      input.value = String(displayedValue(field, state) ?? "");
    }
    if (field.control === "path") input.setAttribute("inputmode", "text");
    if (field.placeholder) input.setAttribute("placeholder", field.placeholder);
    if (field.min != null) input.setAttribute("min", String(field.min));
    if (field.integer) input.setAttribute("step", "1");
    if (field.control === "number" && !field.integer) input.setAttribute("step", "any");
  }
  input.dataset.fieldId = field.id;
  return input;
}


function createField(schema, field, state) {
  const wrapper = element("div", { class: "neurosnake-builder-field" });
  wrapper.dataset.fieldId = field.id;

  const heading = element("div", { class: "neurosnake-builder-field-heading" });
  const inputId = `neurosnake-builder-${field.id}`;
  const label = element("label", { for: inputId }, field.label);
  const helpId = `${inputId}-help`;
  const info = element(
    "button",
    {
      type: "button",
      class: "neurosnake-builder-info",
      "aria-controls": helpId,
      "aria-expanded": "false",
      "aria-label": `Information about ${field.label}`,
    },
    "ⓘ",
  );
  const help = element(
    "div",
    { id: helpId, class: "neurosnake-builder-help", hidden: true },
    field.help,
  );
  info.addEventListener("click", () => {
    const open = info.getAttribute("aria-expanded") === "true";
    info.setAttribute("aria-expanded", String(!open));
    help.hidden = open;
  });
  heading.append(label, info);

  const input = createInput(schema, field, state);
  input.setAttribute("aria-describedby", helpId);
  const error = element("div", {
    id: `${inputId}-error`,
    class: "neurosnake-builder-field-error",
    role: "alert",
    hidden: true,
  });
  wrapper.append(heading, input, help, error);
  return { wrapper, input, error };
}


async function copyCommand(command, outputElement) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(command);
    return;
  }
  const range = document.createRange();
  range.selectNodeContents(outputElement);
  const selection = window.getSelection();
  selection.removeAllRanges();
  selection.addRange(range);
  const copied = document.execCommand("copy");
  selection.removeAllRanges();
  if (!copied) throw new Error("Browser denied clipboard access.");
}


export async function initializeCommandBuilder(root) {
  if (!root || root.dataset.initialized === "true") return;
  root.dataset.initialized = "true";

  let schema;
  try {
    const schemaUrl = new URL(root.dataset.schemaUrl, document.baseURI);
    const response = await fetch(schemaUrl);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    schema = await response.json();
  } catch (error) {
    root.append(
      element(
        "p",
        { class: "neurosnake-builder-error", role: "alert" },
        `The command builder could not load its options: ${error.message}`,
      ),
    );
    return;
  }

  const state = {
    target: schema.targets[0].id,
    values: {},
    touched: new Set(),
    includeDefaults: false,
    format: "multi",
  };
  const fieldNodes = new Map();

  const targetGroup = element("fieldset", { class: "neurosnake-builder-targets" });
  targetGroup.append(element("legend", {}, "Where do you want to run?"));
  for (const target of schema.targets) {
    const choice = element("label", { class: "neurosnake-builder-target" });
    const radio = element("input", {
      type: "radio",
      name: "neurosnake-builder-target",
      value: target.id,
    });
    radio.checked = target.id === state.target;
    radio.addEventListener("change", () => {
      if (!radio.checked) return;
      state.target = radio.value;
      renderFields();
      updateOutput();
    });
    const text = element("span");
    text.append(
      element("strong", {}, target.label),
      element("small", {}, target.description),
    );
    choice.append(radio, text);
    targetGroup.append(choice);
  }

  const essential = element("section", { class: "neurosnake-builder-section" });
  essential.append(element("h2", {}, "Run settings"));
  const essentialGrid = element("div", { class: "neurosnake-builder-grid" });
  essential.append(essentialGrid);

  const advanced = element("details", { class: "neurosnake-builder-advanced" });
  advanced.append(element("summary", {}, "Advanced options"));
  const advancedGrid = element("div", { class: "neurosnake-builder-grid" });
  advanced.append(advancedGrid);

  const outputOptions = element("fieldset", { class: "neurosnake-builder-output-options" });
  outputOptions.append(element("legend", {}, "Command layout"));
  for (const [value, labelText] of [["multi", "Multi-line"], ["single", "Single-line"]]) {
    const label = element("label");
    const radio = element("input", {
      type: "radio",
      name: "neurosnake-builder-format",
      value,
    });
    radio.checked = value === state.format;
    radio.addEventListener("change", () => {
      if (!radio.checked) return;
      state.format = radio.value;
      updateOutput();
    });
    label.append(radio, ` ${labelText}`);
    outputOptions.append(label);
  }

  const messages = element("div", { class: "neurosnake-builder-messages" });
  const errors = element("div", { class: "neurosnake-builder-error", role: "alert", hidden: true });
  const warnings = element("div", { class: "neurosnake-builder-warning", role: "status", hidden: true });
  messages.append(errors, warnings);

  const outputPanel = element("section", { class: "neurosnake-builder-output" });
  outputPanel.append(element("h2", {}, "Generated command"));
  const pre = element("pre", { class: "neurosnake-builder-command" });
  const code = element("code");
  pre.append(code);
  const copyButton = element("button", { type: "button", class: "neurosnake-builder-copy" }, "Copy to clipboard");
  const copyStatus = element("span", { class: "neurosnake-builder-copy-status", role: "status", "aria-live": "polite" });
  copyButton.addEventListener("click", async () => {
    try {
      await copyCommand(code.textContent, code);
      copyStatus.textContent = "Command copied.";
    } catch (error) {
      copyStatus.textContent = `Copy failed: ${error.message} Select the command manually.`;
    }
  });
  outputPanel.append(pre, copyButton, copyStatus);

  root.replaceChildren(targetGroup, essential, advanced, messages, outputOptions, outputPanel);

  function updateConditionalFields() {
    for (const field of fieldsForTarget(schema, state.target)) {
      const nodes = fieldNodes.get(field.id);
      if (!nodes) continue;
      nodes.wrapper.hidden = !isFieldVisible(field, state);
      if (!state.touched.has(field.id)) {
        const value = displayedValue(field, state);
        if (field.control === "checkbox") {
          nodes.input.checked = Boolean(value);
        } else {
          nodes.input.value = String(value ?? "");
        }
      }
    }
  }

  function updateOutput() {
    updateConditionalFields();
    const validation = validateState(schema, state);
    for (const [fieldId, nodes] of fieldNodes) {
      const message = validation.errors[fieldId] ?? "";
      nodes.error.textContent = message;
      nodes.error.hidden = !message;
      nodes.input.setAttribute("aria-invalid", String(Boolean(message)));
      nodes.input.setAttribute(
        "aria-describedby",
        message
          ? `neurosnake-builder-${fieldId}-help neurosnake-builder-${fieldId}-error`
          : `neurosnake-builder-${fieldId}-help`,
      );
    }
    const errorMessages = Object.values(validation.errors);
    errors.textContent = errorMessages.length
      ? "Correct the highlighted values before copying the command."
      : "";
    errors.hidden = errorMessages.length === 0;
    warnings.textContent = validation.warnings.join(" ");
    warnings.hidden = validation.warnings.length === 0;
    copyButton.disabled = !validation.valid;
    copyStatus.textContent = "";
    if (!validation.valid) {
      code.textContent = "Command unavailable until the form is valid.";
      return;
    }
    code.textContent = buildCommand(schema, state, {
      format: state.format,
      includeDefaults: state.includeDefaults,
    });
  }

  function renderFields() {
    essentialGrid.replaceChildren();
    advancedGrid.replaceChildren();
    fieldNodes.clear();
    for (const field of fieldsForTarget(schema, state.target)) {
      const nodes = createField(schema, field, state);
      nodes.input.addEventListener("input", () => {
        state.values[field.id] = field.control === "checkbox"
          ? nodes.input.checked
          : nodes.input.value;
        state.touched.add(field.id);
        updateOutput();
      });
      fieldNodes.set(field.id, nodes);
      const container = field.section === "advanced" ? advancedGrid : essentialGrid;
      container.append(nodes.wrapper);
    }
    advanced.hidden = advancedGrid.childElementCount === 0;
    updateConditionalFields();
  }

  renderFields();
  updateOutput();
}


function initializePage() {
  initializeCommandBuilder(document.querySelector("#neurosnake-command-builder"));
}


if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initializePage, { once: true });
} else {
  initializePage();
}

if (globalThis.document$?.subscribe) {
  globalThis.document$.subscribe(initializePage);
}

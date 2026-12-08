export function quoteShell(value) {
  return `'${String(value).replaceAll("'", "'\\''")}'`;
}


export function targetById(schema, id) {
  const target = schema.targets.find((item) => item.id === id);
  if (!target) throw new Error(`Unknown target: ${id}`);
  return target;
}


export function fieldsForTarget(schema, targetId) {
  return schema.fields.filter((field) => field.targets.includes(targetId));
}


export function resolveDefault(field) {
  return field.default;
}


export function conditionMatches(condition, state) {
  if (!condition) return true;
  const value = state.values[condition.field];
  if (Object.hasOwn(condition, "equals")) return value === condition.equals;
  if (Object.hasOwn(condition, "greaterThan")) {
    return Number(value ?? 0) > condition.greaterThan;
  }
  return true;
}


function optionsForField(schema, field) {
  return field.choiceSet ? schema.choices[field.choiceSet] : (field.options ?? []);
}


function valueFor(field, state) {
  return Object.hasOwn(state.values, field.id)
    ? state.values[field.id]
    : resolveDefault(field);
}


function valueById(schema, id, state) {
  return valueFor(schema.fields.find((field) => field.id === id), state);
}


export function validateState(schema, state) {
  const errors = {};
  const warnings = [];
  targetById(schema, state.target);

  for (const field of fieldsForTarget(schema, state.target)) {
    if (!conditionMatches(field.visibleWhen, state)) continue;
    const value = valueFor(field, state);
    if (typeof value === "string" && /[\u0000-\u001f\u007f]/u.test(value)) {
      errors[field.id] = "Remove line breaks or other control characters.";
    }
    const required = field.required || field.requiredFor?.includes(state.target);
    if (required && (value === "" || value == null)) {
      errors[field.id] = "This value is required.";
    }
    if (field.control === "select" && value !== "" && value != null) {
      const allowed = new Set(optionsForField(schema, field).map((option) => option.value));
      if (!allowed.has(value)) errors[field.id] = "Select one of the available choices.";
    }
    if (field.control === "number" && value !== "" && value != null) {
      const number = Number(value);
      if (!Number.isFinite(number)) {
        errors[field.id] = "Enter a valid number.";
      } else if (field.integer && !Number.isInteger(number)) {
        errors[field.id] = "Enter a whole number.";
      } else if (field.min != null && number < field.min) {
        errors[field.id] = `Enter ${field.min} or more.`;
      }
    }
  }

  if (targetById(schema, state.target).kind === "local") {
    const touchThenRun = valueById(schema, "local_touch_then_run", state);
    if (touchThenRun && valueById(schema, "local_dry_run", state)) {
      errors.local_dry_run = "Disable the preview before using touch-then-run.";
    }
    if (touchThenRun && !valueById(schema, "local_seed_output_dir", state)) {
      warnings.push(
        "Without a previous output tree, touch-then-run resumes the configured output path in place.",
      );
    }
  }

  if (state.target === "cluster" && !valueById(schema, "cluster_resume_from", state)) {
    for (const id of ["cluster_seed_dirs", "cluster_rerun_mrtrix", "cluster_touch_only", "cluster_seed_scope"]) {
      if (valueById(schema, id, state)) errors[id] = "Set Resume from to use this option.";
    }
  }
  if (state.target === "cluster" && valueById(schema, "cluster_plan", state)) {
    for (const id of ["cluster_resume_from", "cluster_touch_only"]) {
      if (valueById(schema, id, state)) errors[id] = "A plan job cannot use this option.";
    }
  }

  return { errors, warnings, valid: Object.keys(errors).length === 0 };
}


function shouldEmit(field, state, includeDefaults) {
  return field.output.emit === "always" || state.touched.has(field.id) || includeDefaults;
}


function targetSegments(schema, state, includeDefaults) {
  const target = targetById(schema, state.target);
  const fixedArgs = valueById(schema, "profile", state) ? [] : (target.fixedArgs ?? []);
  const args = fieldsForTarget(schema, state.target)
    .filter((field) => field.output.kind === "cli" && shouldEmit(field, state, includeDefaults))
    .flatMap((field) => {
      const value = valueFor(field, state);
      if (field.control === "checkbox") return value ? [field.output.name] : [];
      return value === "" || value == null
        ? []
        : [`${field.output.name} ${quoteShell(value)}`];
    });
  return [`bash ${target.launcher}`, ...fixedArgs, ...args];
}


function formatSegments(segments, format) {
  if (format === "single" || segments.length === 1) return segments.join(" ");
  return segments.map((segment, index) => {
    const indent = index === 0 ? "" : "  ";
    const continuation = index === segments.length - 1 ? "" : " \\";
    return `${indent}${segment}${continuation}`;
  }).join("\n");
}


export function buildCommand(schema, state, options = {}) {
  const validation = validateState(schema, state);
  if (!validation.valid) throw new Error("Cannot build an invalid command.");
  const target = targetById(schema, state.target);
  if (!["local", "cluster"].includes(target.kind)) {
    throw new Error(`Unsupported public command target: ${target.kind}`);
  }
  return formatSegments(
    targetSegments(schema, state, Boolean(options.includeDefaults)),
    options.format ?? "multi",
  );
}

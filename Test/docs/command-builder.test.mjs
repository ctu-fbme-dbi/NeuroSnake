import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  buildCommand,
  quoteShell,
  validateState,
} from "../../docs/javascripts/command-builder/model.mjs";


const schema = JSON.parse(await readFile(
  new URL("../../docs/assets/command-builder-options.json", import.meta.url),
));

function state(values = {}, touched = []) {
  return { target: "local", values, touched: new Set(touched) };
}

function clusterState(values = {}, touched = []) {
  return { target: "cluster", values, touched: new Set(touched) };
}


test("builds a cluster plan preview command", () => {
  const values = {
    config: "/data/study/neurosnake.yaml",
    cluster_subjects: "all",
    cluster_batch_size: 15,
    cluster_plan: true,
    cluster_preview: true,
  };
  assert.equal(
    buildCommand(schema, clusterState(values, Object.keys(values)), { format: "single" }),
    "bash cluster/submit.sh --config '/data/study/neurosnake.yaml' --subjects 'all' --batch-size '15' --plan --preview",
  );
});


test("builds a cluster resume command", () => {
  const values = {
    config: "/data/study/neurosnake.yaml",
    cluster_subjects: "sub-01 sub-02",
    cluster_resume_from: "/data/results/previous_run",
    cluster_seed_dirs: "dwi,masks",
    cluster_rerun_mrtrix: true,
  };
  assert.equal(
    buildCommand(schema, clusterState(values, Object.keys(values)), { format: "single" }),
    "bash cluster/submit.sh --config '/data/study/neurosnake.yaml' --subjects 'sub-01 sub-02' --resume-from '/data/results/previous_run' --seed-dirs 'dwi,masks' --rerun-mrtrix",
  );
});


test("cluster target requires a study configuration and subjects", () => {
  const result = validateState(schema, clusterState());
  assert.equal(result.valid, false);
  assert.ok(result.errors.config);
  assert.ok(result.errors.cluster_subjects);
});


test("cluster resume flags need a resume source", () => {
  const result = validateState(schema, clusterState({
    config: "/data/study/neurosnake.yaml",
    cluster_subjects: "all",
    cluster_seed_dirs: "dwi",
    cluster_rerun_mrtrix: true,
    cluster_touch_only: true,
  }));
  assert.equal(result.valid, false);
  assert.ok(result.errors.cluster_seed_dirs);
  assert.ok(result.errors.cluster_rerun_mrtrix);
  assert.ok(result.errors.cluster_touch_only);
});


test("cluster plan job cannot resume or touch", () => {
  const result = validateState(schema, clusterState({
    config: "/data/study/neurosnake.yaml",
    cluster_subjects: "all",
    cluster_plan: true,
    cluster_resume_from: "/data/results/previous_run",
    cluster_touch_only: true,
  }));
  assert.equal(result.valid, false);
  assert.ok(result.errors.cluster_resume_from);
  assert.ok(result.errors.cluster_touch_only);
});


test("local-only checks do not apply to the cluster target", () => {
  const result = validateState(schema, clusterState({
    config: "/data/study/neurosnake.yaml",
    cluster_subjects: "all",
    local_dry_run: true,
    local_touch_then_run: true,
  }));
  assert.equal(result.valid, true);
});


test("local command ignores cluster-only values", () => {
  assert.equal(
    buildCommand(schema, state({ cluster_subjects: "all" }, ["cluster_subjects"]), { format: "single" }),
    "bash workflow/scripts/start_neurosnake.sh --profile profiles/singularity/cpu --dry-run --cores '18'",
  );
});


test("quotes POSIX shell values", () => {
  assert.equal(quoteShell("a b,$USER\`x\`"), "'a b,$USER\`x\`'");
  assert.equal(quoteShell("O'Brien"), "'O'\\''Brien'");
});


test("builds a safe default local CPU preview", () => {
  assert.equal(
    buildCommand(schema, state(), { format: "single" }),
    "bash workflow/scripts/start_neurosnake.sh --profile profiles/singularity/cpu --dry-run --cores '18'",
  );
});

test("custom profile replaces the bundled CPU profile", () => {
  assert.equal(
    buildCommand(
      schema,
      state(
        { profile: "/profiles/custom", local_dry_run: false, cores: 2 },
        ["profile", "local_dry_run", "cores"],
      ),
      { format: "single" },
    ),
    "bash workflow/scripts/start_neurosnake.sh --cores '2' --profile '/profiles/custom'",
  );
});


test("builds a local resume command", () => {
  assert.equal(
    buildCommand(
      schema,
      state(
        {
          local_dry_run: false,
          cores: 4,
          local_seed_output_dir: "/data/results/old",
          local_touch_then_run: true,
        },
        ["local_dry_run", "local_seed_output_dir", "local_touch_then_run"],
      ),
      { format: "single" },
    ),
    "bash workflow/scripts/start_neurosnake.sh --profile profiles/singularity/cpu --cores '4' --seed-output-dir '/data/results/old' --touch-then-run",
  );
});


test("rejects touch-then-run in preview mode", () => {
  const result = validateState(schema, state({
    local_seed_output_dir: "/data/results/old",
    local_touch_then_run: true,
  }));
  assert.equal(result.valid, false);
  assert.ok(result.errors.local_dry_run);
});


test("warns when in-place resume has no seed source", () => {
  const result = validateState(schema, state({
    local_dry_run: false,
    local_touch_then_run: true,
  }));
  assert.equal(result.valid, true);
  assert.equal(result.warnings.length, 1);
});


test("validates numeric bounds and control characters", () => {
  const result = validateState(schema, state({
    cores: 0,
    config: "bad\npath",
  }, ["cores", "config"]));
  assert.ok(result.errors.cores);
  assert.ok(result.errors.config);
});


test("renders multiline and single-line commands from the same segments", () => {
  const single = buildCommand(schema, state(), { format: "single" });
  const multi = buildCommand(schema, state(), { format: "multi" });
  assert.equal(multi.replaceAll(" \\\n  ", " "), single);
});

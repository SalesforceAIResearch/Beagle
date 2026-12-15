# OSWorld-V2 integration

This page describes the PR that brings the OSWorld-V2 work into Beagle, in five commit groups: what it adds,
how we showed that a default run is unchanged, the full list of changes a default run can see, and
which parts were validated only on OSWorld-V2.

The base is origin/main `73e112f`. The rule for the whole PR: **a behaviour change runs only when
its config field is set away from its default**. The default of every new field reproduces what
origin/main did.

## 1. What the PR adds

| Group | Adds | Default run |
|---|---|---|
| 1 | Golden fixtures of origin/main's gate and prompt behaviour, with a replay test. The `EvolveHooks` protocol on `Benchmark` (no callers yet). Runtime kind `benchmark-managed` (`NoOpContainerRuntime`). | unchanged |
| 2 | The OSWorld-V2 integration fields on `DarwinXConfig` / `PipelineConfig`, and the behaviour behind each: the per-task mean gate, lineage bookkeeping and history, near-miss repair, proposer evidence through the hooks, active-task claims, step-error tolerance, the baseline infra abort, gate recompute, `baseline_from`, the skill/code/env lanes, and whole-token task-id matching. | one fix (section 3) |
| 3 | The golden replay also records every proposer call. The Claude Code proposer editor replaces the stub, and the vendor backend is retired. The proposer sandbox, behind `proposer_sandbox`. | changes for `META_AGENT=claude_code` only (section 3) |
| 4 | The `osworld_v2` benchmark plugin (`beagle/benchmarks/osworld_v2/`) and `OSWorldEvolveHooks`. Three evolvee adapters (opengcua, vanilla, agent-s3). The launcher `scripts/osworld_v2/launch_evolve.sh`, the templates under `examples/osworld_v2/`, and [`benchmarks/osworld_v2.md`](benchmarks/osworld_v2.md). The plugin tests. | unchanged |
| 5 | This page, the changelog entries, the PR description ([`pr/PR.md`](pr/PR.md)), and docstring cleanup in the golden harness. | unchanged |

Core talks to a benchmark only through `EvolveHooks`. Core has no `osworld_v2` import and reads
no new environment variable. The hooks are:

- `edit_lint`, `lint_rules_text`, `related_apps`, `classify_infra`, `sample_scores`,
  `tasks_report`, `proposer_traces`, `env_gate`, `base_task_id` (group 1);
- `run_identity`, `lane_scope` (group 2);
- `claimed_instructions` (group 3);
- `after_eval` (group 4).

`Benchmark.evolve_hooks(block=None)` receives the campaign's benchmark block when its signature
takes one.

Every new field is listed, with its default, what that default does, and the OSWorld-V2 value, in
[`darwinx-configuration.md` → OSWorld-V2 integration fields](darwinx-configuration.md#osworld-v2-integration-fields).

## 2. How "no default change" was proven

### Golden fixtures

`tests/fixtures/golden_main/` holds 58 cases. They were generated on a clean origin/main `73e112f`
before any other change. `tests/unit/test_golden_default_behaviour.py` replays them on the current
tree: 64 tests, the 58 cases plus checks of the manifest, the proposer-call record, environment
leaks and the stub tables. There is no xfail list. Each replay runs with every `DARWINX_*` key and `META_AGENT` cleared, and the case's own
config applied through `DarwinXConfig.to_driver_env()`. `cfg` is built from `PipelineConfig`'s
declared defaults, so any field added later runs at its default with no per-field stub.

| Seam | Cases | What it pins |
|---|---|---|
| `run_iteration` | 24 | The whole `_run_iteration`: Layer-2 scan, canary pick, Layer-3 canary verdict, accept/revert. Also every proposer call (`meta_agent_calls`): stage, workspace, model, plan mode, effort, timeout, prompt length. Covers the existing knobs `fractional_gate`, `confirm_before_parent`, `guard_canary_count` and `reasoned_verdict`. |
| `finalize` | 7 | `_finalize`: claimed-win propagation, deltas, the `improved` rule, node status. |
| `mini_eval_screened` | 3 | `_run_mini_eval_screened`, including the `gate_escalate_k` borderline re-run. |
| `acquire_claims` | 2 | `_acquire_claimed_tasks` on a seeded sqlite DB, with and without `priority_tasks`. |
| `prompt` | 5 | The analyze and implement prompts (evolve and resolve) and the review prompt (evolve), byte for byte, with fixed `/fx/` paths. |
| pure gate parts | 17 | `resolver_final`, `improved_spec`, `task_deltas`, `scan_diff`, `scan_diff_locality`, `anti_cheat`, `env_predicates` (including `confirm_before_parent`'s predicates). |

**Stub tables** (`tests/golden/harness.py`). Every driven seam ends with `Patcher.check`, which
fails the case if anything outside the seam's own tables was patched. All verdict code runs
unstubbed.

| Table | Seam | Contents |
|---|---|---|
| `_STUBBED` | run_iteration | The proposer stages (`meta_agent.run`, the three prompt renderers, `_save_prompt`, `_effort_append`), git (`worktree.*`), DB writes (`tree.append_commits`, `tree.get_node`, `_persist_iteration_outcome`), eval archiving, a few logging helpers, and the mini-eval job (`_run_mini_eval_screened`). |
| `_SPIED_RUN_ITERATION` | run_iteration | `_mixture_floor_allows`, pass-through and recorded. |
| `_STUBBED_REASONED_VERDICT` | run_iteration, reasoned-verdict cases | `reasoned_verdict.decide`, the LLM call only. |
| `_STUBBED_FINALIZE` | finalize | Git, DB writes, eval archiving, and the final eval job (`_run_full`, `eval_runner.run_full_avg_k`, `eval_runner.run_subset`). |
| `_STUBBED_MINI_EVAL_SCREENED` | mini_eval_screened | `_run_mini_eval`, recorded once per k. |
| `_SPIED_ACQUIRE_CLAIMS` | acquire_claims | `pool.pick_and_claim`, pass-through and recorded. |

**Regenerating.** The fixtures are a record of origin/main, so regenerate them only on a clean
`73e112f` with the current harness, then compare:

```bash
git worktree add --detach ../golden-main 73e112f
mkdir -p ../golden-main/tests/golden && cp tests/golden/*.py ../golden-main/tests/golden/
(cd ../golden-main && PYTHONPATH=. python -B tests/golden/gen_main_golden.py)
diff -r ../golden-main/tests/fixtures/golden_main tests/fixtures/golden_main   # expect no output
git worktree remove --force ../golden-main
```

### The default path itself

Under defaults the only new lines executed are the 115 flag checks and hook defaults listed in [`docs/path_equivalence.md`](path_equivalence.md); the function-call sequence of every golden case and of `SelfEvolvePipeline.__init__` equals main's. Two more replays pin it:

- `tests/unit/test_golden_call_sequence.py`: for every golden case and for
  `SelfEvolvePipeline.__init__` (a path case on a minimal campaign; `_STUBBED_INIT` stubs
  only the pipeline id), the functions entered in
  `vendor/evolve/pipeline.py`, in order, recorded on `73e112f`
  (`tests/fixtures/golden_main/calls/`). The tip's sequence must equal it once the new dispatch
  functions (`_hook_on`, `_prompt_extras_on`, ...) are dropped.
- `tests/unit/test_default_path_allowlist.py`: every line the golden replay executes that
  origin/main's replay did not (`default_path_main_executed.json`) must be in
  `default_path_allowlist.json`: the flag and dispatch checks, and `EvolveHooks` defaults. Any
  other line is a default-path leak; the generator refuses to write while one exists.

Both fixtures are regenerated like the golden ones: copy `tests/golden/*.py` to a clean
`73e112f`, run `gen_main_golden.py` then `gen_main_paths.py`, and compare. The allowlist and
`docs/path_equivalence.md` come from `gen_default_path_allowlist.py` on the current tree.

### Other checks, run on every commit of the PR

- The 68 test files of origin/main, restored unmodified, pass against the new code. The same 974
  test ids are collected on origin/main and on the PR's tip.
- `DarwinXConfig().to_driver_env()` is `{}`: a default config sets no `DARWINX_*` variable.
- No core module imports `osworld_v2`, and the added core lines contain no new environment read.
- Per field, `test_lineage_flags_default`, `test_evidence_flags_default` and the per-feature
  default-off cases check that the default reaches none of the new code, and that each field turns
  on only its own steps.
- With `META_AGENT=claude_code`, an end-to-end run (a fake `claude` binary, a local health
  endpoint) runs the same stages in the same workspace as `73e112f`. The argv is origin/main's
  without the prompt, and the prompt arrives on stdin.

## 3. Every change a default run can see

**For everyone:**

1. When a pipeline fails, `_mark_failed` now closes the pipeline's open `running` row in
   `iteration_outcomes` (outcome `failed`, reason `pipeline failed: ...`). Before, that row
   stayed `running` for good. This is a bug fix, so it has no flag.
2. Log only: if a campaign's benchmark hooks cannot be resolved (unreadable config, no
   `benchmark.name`, unknown name, or an `evolve_hooks()` that raises or returns something else),
   `run.log` gets a warning
   naming the reason. Behaviour is unchanged. Under `gate_basis: task_mean` the same case is an
   error instead.

**For `META_AGENT=claude_code` users** (the `cursor` default is unchanged):

3. The prompt goes to `claude` on stdin instead of argv. The rest of the argv is the retired
   backend's.
4. The child runs in its own process group, and on a timeout the whole group is killed. Its
   stderr is merged into the stage log, with no `---STDERR---` separator.
5. `CursorResult.usage` is filled with the four-bucket token counts instead of `{}`.
6. `CLAUDE_META_BASE_URL` is no longer read. `ANTHROPIC_BASE_URL` is still inherited, and
   `claude_code.base_url` / `claude_code.env_file` can set it. The `/health` probe runs only
   when a base URL is known; with none it is skipped (before, the stage failed). Set
   `health_check: false` to turn it off.

**Only with a benchmark that implements them:**

- `run.json`'s per-benchmark summary has `num_unmeasured` only when the grader sets it.
- The evolve dry run prints a `hooks : <class>` line only under `gate_basis: task_mean`, for a
  benchmark with its own hooks.

Nothing else differs under defaults. Every other commit states "Changes under default settings:
none"; the golden replay, the call-sequence replay and the default-path allowlist check it.

## 4. What is validated only on OSWorld-V2

The OSWorld-V2 templates (`examples/osworld_v2/`) turn on these fields:

- `gate_basis: task_mean`, with `final_keep_rule: claimed` and `gate_tolerance: parent_sd`;
- `canary_escalate_k`, `escalate_claimed`, `rerun_allzero_parent_min`;
- `claim_active_failing_only`, `step_error_tolerance`, `infra_abort_rate`;
- `lineage_history`, `near_miss_repair`, `self_contrast_traces`, `failing_claimed_traces`;
- `task_id_match: token`, `prompt_dir`;
- `proposer_sandbox` on the skill lane, `env_rate` on the env lane.

These fields, and those a campaign sets itself (`baseline_from`, the `lineage_heldout_*` fields,
the `teacher_*` fields, `skill_rate`), were run end to end only on OSWorld-V2 with its native
runner. Other benchmarks get them through the same hooks, but their hook implementations are the
generic defaults, and only unit tests cover that path.

Further limits:

- `proposer_sandbox` needs Linux with `sudo -n unshare`. It supports skill nodes only: lane trees
  are copied into the sandbox and never copied back, so config validation and pipeline start
  refuse it together with `env_rate > 0` or `skill_rate < 1`.
- The evolvee adapters read each harness's own trace format. agent-s3 records no cache-write
  count, so its `cache_write` is 0. The ATIF trajectory is written best effort: the native
  trace has no per-step token metrics and no tool-call ids.
- The guest image, the OSWorld-V2 tree and the evolvee repos are the user's own. The launcher
  checks that they exist but ships none of them. See
  [`benchmarks/osworld_v2.md`](benchmarks/osworld_v2.md).

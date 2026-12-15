# Integrate OSWorld-V2 into DarwinX: golden default replay, integration fields, proposer sandbox, and the osworld_v2 plugin

One PR in five commit groups (19 commits on `main` `73e112f`; 317 files, +48414 / −600). Each
group is a commit range (given at the top of each group below), and the last commit of each
group passes the full unit suite on its own. Group 1 adds golden fixtures of `main`'s default behaviour. Groups 2 and 3 port the
OSWorld-V2 campaign behaviour into DarwinX behind typed config fields. Group 4 adds the
`osworld_v2` benchmark plugin. Group 5 adds the docs.

**Defaults are unchanged** apart from the items each group lists under "Changes under default
settings" (a bug fix in group 2, and the Claude Code editor for `META_AGENT=claude_code` users in
group 3). To prove it, the PR carries golden fixtures of `main`'s gate verdicts, keep decisions,
claim picks, proposer calls and prompts, all generated on an untouched `73e112f`: 58 cases,
replayed by 64 tests, with no xfail at any group's last commit. origin/main's 68 test files pass unmodified at
every group's last commit. A default config sets no `DARWINX_*` variable. Core never imports the plugin.
Under defaults the only new lines executed are the 115 flag checks and hook defaults listed in [`docs/path_equivalence.md`](../path_equivalence.md); the function-call sequence of every golden case and of `SelfEvolvePipeline.__init__` equals main's. The full argument is in
[`docs/osworld-v2-integration.md`](../osworld-v2-integration.md).

## Group 1: Golden replay of origin/main defaults, the EvolveHooks protocol, and the benchmark-managed runtime

Commits `0c54545..f6a7276`. 3 commits, 133 files, +15440 / −12:

- Add golden fixtures of origin/main's default gate and prompt behaviour
- Add the EvolveHooks protocol to Benchmark, with no callers
- Add runtime kind "benchmark-managed" (NoOpContainerRuntime)


### Summary

This group lays the groundwork for the OSWorld-V2 integration without changing behaviour. It records
51 golden cases of origin/main's default gate verdicts, claim picks and proposer prompts,
generated on an untouched `73e112f` before any other change. Group 2 adds the 7 finalize cases
and group 3 the proposer-call record, each generated on `73e112f` with the then-current harness.
The replay runs in the normal unit suite, so every later group has to keep them green. There
is no xfail list, and the stub tables are spelled out and enforced per seam. Two more replays
pin the default path itself: each case's `pipeline.py` call sequence, and the new lines a
default run executes (frozen allowlist of flag checks). The group also adds
`Benchmark.evolve_hooks()`, which returns an `EvolveHooks` whose methods are all no-ops or
identity. This is the one seam through which DarwinX will reach benchmark-specific logic, and
nothing calls it yet. Last, it adds runtime kind `benchmark-managed` (`NoOpContainerRuntime`) for
benchmarks whose own runner starts and stops their environments.

### Changes under default settings

None.

### Verify locally

```bash
python -m pytest tests/unit -q
python -m pytest tests/unit/test_golden_default_behaviour.py -q -rxX
python -m pytest tests/unit/test_evolve_hooks.py tests/unit/test_benchmark_managed_runtime.py -q
```

### Acceptance at the group tip

| Check | Result |
|---|---|
| Unit suite | 1090 passed |
| Golden replay tests | 53 passed, 0 xfail |
| origin/main's 68 test files, unmodified | 974 passed, 1 skipped |
| `DarwinXConfig().to_driver_env()` | `{}` |
| Host-path grep, leak scan | 0 |

## Group 2: OSWorld-V2 integration fields: the per-task mean gate, lineage, proposer evidence, claims, baseline_from and lanes

Commits `dfdb308..30a111a`. 6 commits, 86 files, +13369 / −68:

- Declare the OSWorld-V2 integration fields on DarwinXConfig and PipelineConfig
- Gate and keep on per-task mean score behind gate_basis=task_mean
- Port lineage bookkeeping, lineage history and near-miss repair behind their fields
- Route proposer evidence through the benchmark hooks
- Port claims, step errors, baseline infra, suspicious zeros, gate recompute and baseline_from
- Port the skill, code and env lanes behind skill_rate and env_rate


### Summary

This group declares the OSWorld-V2 integration fields on `DarwinXConfig` and `PipelineConfig`
under the same name. Values pass through as hparams, not as `DARWINX_*` variables. It ports the
behaviour behind each field:

- the per-task mean gate and keep rule (`gate_basis: task_mean`, `final_keep_rule: claimed`,
  `gate_tolerance: parent_sd`, canary escalation, the all-zero parent re-run);
- lineage bookkeeping, lineage history and near-miss repair;
- proposer evidence (edit lint, related apps, teacher, failing, self-contrast and repair traces,
  trace stats, TASKS.json, `prompt_dir`) routed through the benchmark's `EvolveHooks`;
- active-task claims, step-error tolerance, the baseline infra abort, suspicious-zero reports,
  gate recompute and `baseline_from`;
- the skill/code/env lanes;
- whole-token task-id matching in Layer 2.

Every new field's `PipelineConfig` default reproduces origin/main, and with the defaults the
pipeline runs origin/main's code paths. Core never imports a benchmark: all benchmark-specific
reads go through the hooks, which gain `run_identity` and `lane_scope`. The golden replay adds a
`finalize` seam with 7 cases, generated on `73e112f`. The fields are documented in
`docs/darwinx-configuration.md`, OSWorld-V2 integration fields.

### Changes under default settings

- Bug fix, no flag: `_mark_failed` closes the pipeline's open `running` row in
  `iteration_outcomes` (outcome `failed`, reason `pipeline failed: ...`). Before, the row stayed
  `running` for good.
- Log only: when the campaign's benchmark hooks cannot be resolved, `run.log` gets a warning
  naming the reason. Behaviour is unchanged.

### Verify locally

```bash
python -m pytest tests/unit -q
python -m pytest tests/unit/test_golden_default_behaviour.py -q -rxX
python -m pytest tests/unit/test_darwinx_osworld_fields.py tests/unit/test_lineage_flags_default.py tests/unit/test_evidence_flags_default.py -q
```

### Acceptance at the group tip

| Check | Result |
|---|---|
| Unit suite | 1613 passed |
| Golden replay tests | 62 passed, 0 xfail |
| origin/main's 68 test files, unmodified | 974 passed, 1 skipped |
| `DarwinXConfig().to_driver_env()` | `{}` |
| New environment variables, `osworld_v2` imports in core | 0 |
| Host-path grep, leak scan (per commit) | 0 |

## Group 3: Claude Code proposer editor and the proposer sandbox

Commits `9a79c71..2755cd8`. 3 commits, 59 files, +5595 / −327:

- Record every proposer call in the golden run_iteration cases
- Replace the Claude Code stub with the ported editor; retire the vendor backend
- Port the proposer sandbox behind proposer_sandbox


### Summary

This group does three things.

- **Golden replay.** The golden `run_iteration` cases now record every proposer call (stage,
  workspace, model, plan mode, effort, timeout, prompt length), so the default proposer call path
  is pinned as well. The fixtures were regenerated on `73e112f`; the only difference is the new
  key.
- **Claude Code editor.** The ported Claude Code editor replaces the `claude_code` stub, and the
  vendor backend is retired. On the host the editor uses the retired backend's argv, with the
  prompt on stdin. Usage is normalised into the four `Usage` buckets. A `/health` preflight runs
  when a base URL is known.
- **Proposer sandbox.** `proposer_sandbox` runs each proposer stage (analyze, implement, review,
  select, learnings) in a per-stage mount namespace. It has an exec-environment allowlist and a
  reads audit: a read of grader material ends the iteration with a rollback. A `## Sandbox rules`
  block in the analyze and implement prompts states those rules. Host-specific hiding is config
  (`sandbox_hide_paths`, `sandbox_strip_globs`). The sandbox supports skill nodes only: lane
  trees are copied in and never copied back, so it is refused together with `env_rate > 0` or
  `skill_rate < 1`.

### Changes under default settings

For `META_AGENT=claude_code` only (the `cursor` default is unchanged):

- the prompt goes to `claude` on stdin, not argv;
- the child runs in its own process group, and its stderr is merged into the stage log;
- `CursorResult.usage` is filled instead of `{}`;
- `CLAUDE_META_BASE_URL` is no longer read (`ANTHROPIC_BASE_URL` is still inherited);
- the `/health` probe is skipped when no base URL is known.

For everyone else: none. With `proposer_sandbox` off, the five call sites call `meta_agent.run`
as before, and the prompts are byte-identical.

### Verify locally

```bash
python -m pytest tests/unit -q
python -m pytest tests/unit/test_golden_default_behaviour.py -q -rxX
python -m pytest tests/unit/test_claude_code_proposer.py tests/unit/test_sandbox_rules_prompt.py tests/unit/test_sandbox_select_learnings.py -q
```

### Acceptance at the group tip

| Check | Result |
|---|---|
| Unit suite | 1767 passed, 5 skipped (root-only sandbox cases) |
| Golden replay tests | 64 passed, 0 xfail, including `meta_agent_calls` |
| origin/main's 68 test files, unmodified | 974 passed, 1 skipped |
| Fixtures regenerated on `73e112f` | byte-identical |
| End-to-end, `META_AGENT=claude_code` vs `73e112f` | same stages and workspace; argv equals main's minus the prompt; prompt on stdin |
| Host-path grep, leak scan (per commit) | 0 |

## Group 4: OSWorld-V2 benchmark plugin, evolvee adapters, launcher and templates

Commits `3688a5a..66a3918`. 4 commits, 75 files, +13123 / −4:

- Add the OSWorld-V2 benchmark plugin and its EvolveHooks
- Add the three OSWorld-V2 evolvee adapters with usage, ATIF and unmeasured counts
- Add the OSWorld-V2 launcher, templates and docs
- Port the OSWorld-V2 plugin tests


### Summary

This group adds `beagle/benchmarks/osworld_v2/`. It runs OSWorld-V2 through the benchmark's native
runner, and `OSWorldEvolveHooks` implements every `EvolveHooks` method. Core gets two additive
pieces: `EvolveHooks.after_eval(job_dir, **ctx)`, called only when a benchmark overrides it, and
`Benchmark.evolve_hooks(block=None)`, which passes the campaign's benchmark block. Gate recompute
is available as `python -m beagle.benchmarks.osworld_v2.regate`, with `--candidate`.

There are three evolvee adapters: opengcua, vanilla and agent-s3. Each maps its
harness's token usage into the four `Usage` buckets and writes an ATIF `agent/trajectory.json`,
best effort. The grader reports `num_unmeasured`, which `run.json` carries.

`scripts/osworld_v2/launch_evolve.sh` is the generic launcher. Before launching it checks the
credentials file mode, that the config is clean and tracked, the commit pin, the hooks, the guest
count against `options.vm_cap`, and disk; it contains no host paths. Three templates under
`examples/osworld_v2/` carry the full hparam block. Setup is documented in
`docs/benchmarks/osworld_v2.md`. The plugin's tests are ported to `tests/unit/osworld_v2/`. Other
benchmarks' graders leave `num_unmeasured` unset, so their `run.json` is unchanged, and the evolve
dry run prints a `hooks :` line only under `gate_basis: task_mean`, for a benchmark with its own
hooks.

### Changes under default settings

None.

### Pre-existing gaps found during internal testing

- Transport-exhaustion requeue (found during internal testing). The runner requeued an
  episode without a score only on `Anthropic API failed too many times`. opengcua's
  `model request failed after N attempts` fell through to a measured zero with `crash.json`.
  The gap predates the integration; it is fixed in this group. The matcher now also accepts opengcua's message and,
  from any harness, a retries-exhausted message whose traceback shows a socket read or a
  connection reset. All three go through the same requeue path and the same
  `llm_transport_exhausted.jsonl` accounting. Tests: `tests/unit/osworld_v2/test_llm_transport_requeue.py`.

### Verify locally

```bash
python -m pytest tests/unit -q
python -m pytest tests/unit/test_golden_default_behaviour.py -q -rxX
python -m pytest tests/unit/osworld_v2 tests/unit/test_after_eval_hook.py -q
```

### Acceptance at the group tip

| Check | Result |
|---|---|
| Unit suite | 2034 passed, 5 skipped |
| Golden replay tests | 64 passed, 0 xfail |
| origin/main's 68 test files, unmodified | 974 passed, 1 skipped |
| `beagle evaluate --dry-run` (evaluate template, public task ids `001` and `002` in place of the placeholders) | config valid, task list resolved with the placeholders replaced, no guest started |
| `beagle evolve --dry-run` (skill-lane and env-lane templates) | config valid, `hooks : OSWorldEvolveHooks` |
| Host-path grep over `beagle/ examples/ scripts/ docs/` | 0 |
| Leak scan (per commit) | 0 in every category |

## Group 5: OSWorld-V2 integration docs, changelog and PR description

Commits `70b8714` to the branch tip. 3 commits, 10 files, +715 / −17:

- Describe the golden harness without references to planning notes
- Document the OSWorld-V2 integration and add changelog entries
- Add the description of the integration PR


### Summary

This group closes the PR with documentation. `docs/osworld-v2-integration.md` covers:

- what each group adds;
- how "no default change" was proven: the golden cases and the seams they cover, the six stub
  tables, how to regenerate the fixtures on `73e112f`, and the other checks run on every commit;
- the complete list of changes a default run can see;
- what was validated only on OSWorld-V2.

`CHANGELOG.md` gets one entry per group under Unreleased, and the README's doc table links the new
page. The PR description lives in `docs/pr/PR.md`. The golden harness, generator and replay
docstrings now point at the in-tree stub table and case matrix instead of planning notes that
are not in the repository.

### Changes under default settings

None.

### Verify locally

```bash
python -m pytest tests/unit -q
python -m pytest tests/unit/test_golden_default_behaviour.py -q -rxX
git worktree add --detach ../golden-main 73e112f && mkdir -p ../golden-main/tests/golden && cp tests/golden/*.py ../golden-main/tests/golden/ && (cd ../golden-main && PYTHONPATH=. python -B tests/golden/gen_main_golden.py) && diff -r ../golden-main/tests/fixtures/golden_main tests/fixtures/golden_main && echo identical
```

## Acceptance at the PR tip

| Check | Result |
|---|---|
| Unit suite | 2034 passed, 5 skipped |
| Golden replay tests | 64 passed, 0 xfail |
| origin/main's 68 test files, unmodified | 974 passed, 1 skipped (origin/main's own unit suite: 965 passed) |
| Fixtures regenerated on `73e112f` | byte-identical |
| Call-sequence replay | 58 of 58 golden cases and the `__init__` path case equal main, 0 xfail |
| New lines executed under defaults | 115: flag, dispatch and hook-resolution checks and one hook default; class (c) 0 |
| Host-path grep over `beagle/ examples/ scripts/ docs/` | 0 |
| Leak scan of `git diff origin/main` as a whole | 0 in every category |

Per group tip: unit 1090 / 1613 / 1767 + 5 skipped / 2034 + 5 skipped / 2034 + 5 skipped; golden 53 / 62 / 64 / 64 / 64, 0 xfail in every group.

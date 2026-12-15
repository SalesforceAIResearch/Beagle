# Changelog

> Notable changes to beagle, newest first. Entries describe **what changed for a user and why**. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). 

## [Unreleased]

The OSWorld-V2 integration, one PR in five commit groups. Under default settings a run is unchanged
except for the items listed in
[docs/osworld-v2-integration.md](docs/osworld-v2-integration.md#3-every-change-a-default-run-can-see).

### Added

- **Integration docs and the PR description (group 5).** [docs/osworld-v2-integration.md](docs/osworld-v2-integration.md)
  covers what the PR adds, how the golden fixtures prove the default path is unchanged (what
  they cover, the stub tables, how to regenerate them), the full list of changes a default run
  can see, and what was validated only on OSWorld-V2. The golden harness docstrings no longer
  refer to planning notes that are not in the repository.
- **OSWorld-V2 benchmark plugin (group 4).** `beagle/benchmarks/osworld_v2/` runs OSWorld-V2
  through its native runner, with `OSWorldEvolveHooks` implementing every `EvolveHooks` method.
  Three evolvee adapters (opengcua, vanilla, agent-s3) report token usage in the four
  `Usage` buckets and write an ATIF `agent/trajectory.json`, best effort. The grader reports
  `num_unmeasured`. Also new: `scripts/osworld_v2/launch_evolve.sh` (preflight for guest count,
  disk and the commit pin), three templates under `examples/osworld_v2/`, and
  [docs/benchmarks/osworld_v2.md](docs/benchmarks/osworld_v2.md). In core the plugin adds only
  `EvolveHooks.after_eval` and `Benchmark.evolve_hooks(block)`. Nothing changes for other
  benchmarks.
- **Proposer sandbox, behind `proposer_sandbox` (group 3).** Each proposer stage runs in its own
  mount namespace, and its reads are audited. A read of grader material ends the iteration, and
  the prompt states the rules. It supports skill nodes only: lane trees are not copied back, so
  configs that combine it with `env_rate > 0` or `skill_rate < 1` are refused. Off by default.
- **OSWorld-V2 integration fields (group 2).** These are new `DarwinXConfig` / `PipelineConfig`
  fields: the per-task mean gate (`gate_basis: task_mean` and its companions), lineage
  bookkeeping and history, near-miss repair, proposer evidence through the benchmark hooks,
  active-task claims, step-error tolerance, the baseline infra abort, gate recompute,
  `baseline_from`, the skill/code/env lanes, and whole-token task-id matching. Each one is off
  at its default, and the default reproduces the earlier behaviour. They are listed in
  [docs/darwinx-configuration.md](docs/darwinx-configuration.md#osworld-v2-integration-fields).
- **Golden replay, `EvolveHooks` and the `benchmark-managed` runtime (group 1).** Fixtures of
  origin/main's gate verdicts and proposer prompts (58 cases) are replayed on every test run. A
  later change to the default path fails a named case, and so does a change to a case's
  `pipeline.py` call sequence or a new line executed under defaults outside the allowlist of
  flag checks ([docs/path_equivalence.md](docs/path_equivalence.md)).
  `Benchmark.evolve_hooks()` is the single
  seam through which DarwinX reaches benchmark-specific logic. Runtime kind `benchmark-managed`
  is for benchmarks whose runner manages its own environments.

### Changed

- **The Claude Code proposer editor replaces the stub (group 3).** This affects only
  `META_AGENT=claude_code`:
  - the prompt goes on stdin;
  - the child runs in its own process group, and its stderr goes into the stage log;
  - `CursorResult.usage` is filled;
  - `CLAUDE_META_BASE_URL` is no longer read (use `claude_code.base_url` or `ANTHROPIC_BASE_URL`);
  - the `/health` probe is skipped when no base URL is known.

  The vendor backend `vendor/evolve/claude_code_agent.py` is removed. The `cursor` default is
  unchanged.

### Fixed

- **A failed pipeline no longer leaves its iteration outcome as `running` (group 2).**
  `_mark_failed` now closes the open `running` row in `iteration_outcomes`, with outcome
  `failed`.

## [v0.0.2] — 2026-09-17

### Fixed

- **Rollouts no longer fail on task images whose Linux distribution has reached end of life.**
  A retired suite can keep serving a package index after its pool has been emptied, so the
  in-container git bootstrap resolved package versions whose files no longer exist and every
  affected trial died with `git bootstrap failed after 3 attempts` before the agent ever ran.
  Debian 11 entered this state in September 2026 — its security index still advertised
  `deb11u5` builds that had been purged, and had not yet been republished to
  `archive.debian.org` — which broke two terminal-bench tasks (`qemu-alpine-ssh`,
  `qemu-startup`) for *every* agent. The bootstrap now falls back to the distribution's `main` archive, which is still served,
  after the normal install has already failed. Three properties are deliberate:

  - it is **inert** unless the normal path fails, so images on a supported release are
    unaffected;
  - the suite codename and the package version to downgrade to are both **read from the
    container** at run time, so nothing is pinned to one release;
  - apt is redirected at temporary files, so the container's own `/etc/apt` is **left
    untouched** — an agent that shells out to `apt` later still sees its image's real sources.

  This is a workaround for a live archive inconsistency and is marked for removal in
  `beagle/benchmarks/harness/_common.py`; drop it once the affected packages are reachable
  again.

- **`beagle.tools.onboard` recovers from an interrupted seed.** Creating the experiment-copy
  repo and seeding it are separate network operations. When creation succeeded but the upstream
  fetch did not, the copy was left existing-but-empty, and re-running the same command failed
  with `ref 'baseline' not found on upstream` — a confusing message, since the missing ref is on
  the *copy*, not upstream. Recovery needed the destructive `--reseed`. An empty copy is now
  treated as a fresh one, so simply re-running the command repairs it. A non-empty copy still
  follows the existing skip/reseed rules, so nothing can be silently overwritten.

- **`onboard` no longer offers a GitHub token to other hosts.** Token injection was applied to
  any `https://` URL, which meant an upstream hosted somewhere other than github.com would be
  handed a GitHub PAT that cannot authenticate there. Injection is now limited to `github.com`;
  other hosts authenticate by their own means (an SSH remote, for instance).

- **An unreachable LLM gateway now fails before anything is spent.** Previously a wrong or dead
  endpoint produced a *silent* full-sweep failure: every trial installed cleanly, started work,
  exhausted its own retries and recorded a clean completion with zero tokens, so the run scored
  0.000 and looked like a capability result rather than broken plumbing. `beagle evaluate` now
  TCP-connects to the resolved endpoint before acquiring any container, and refuses to start if
  nothing is listening. `--dry-run` reports the same check.

  The check is by **route type, not vendor**: a `gateway` route (any OpenAI-compatible
  `api_base`) is probed, as is a deployment-native `internal` route; a `direct` first-party
  provider is deliberately not, since it is not an endpoint beagle operates and probing it would
  false-fail behind an egress proxy.

  When the failing endpoint came from the environment and `.env` disagrees, the error says so
  explicitly. That case is otherwise very hard to diagnose: `.env` reads correct, yet a variable
  already exported in the shell takes precedence over it, so re-running whatever writes `.env`
  cannot help.

### Added

- **Optional per-solved-task latency and cost columns in the results dashboard.** A checkbox —
  *"Also show latency & cost per SOLVED task"*, off by default — adds `[solved]Latency/task (s)`
  and `[solved]Cost/task ($)` beside the existing all-task columns.

  They are **additional**, never a replacement: the existing columns answer "what does attempting
  a task cost", which mixes in failures that can be cheap (died early) or expensive (burned the
  whole budget getting nowhere); the new ones answer "what does solving one cost", which is the
  figure worth comparing across harnesses. Both populations are visible side by side. Cells are
  blank rather than `0` where a benchmark solved nothing, since `0` would read as "free".

- **A `Version` column in the dashboard, immediately after `Harness`**, labelled
  `<version>_<ref6>` — for example `20260826_f0d15a`.

  Both halves earn their place: the declared version alone stops distinguishing runs once
  evolution starts, because every candidate inherits its baseline's version, while the commit ref
  alone is unreadable and loses the name the harness was onboarded under. Together they stay
  meaningful in both modes — several benchmark rows sharing one `<version>_<ref6>` are visibly
  the same candidate.

  The version is read from the canonical config the run recorded, falling back to the onboarding
  manifest and finally to a short ref. It is deliberately *not* parsed out of the run directory
  name, which only carries a version for generated configs and would be wrong silently otherwise.

- **An end-to-end runbook for onboarding a new agent harness**, `docs/onboarding-an-agent.md`:
  the up-front questions worth answering before writing code, the `install`/`run_in` split for
  network-phased harnesses, the contracts an adapter must honour (timeout resolution, token
  normalisation, ATIF trajectories, patch capture, egress declaration, provider routing), how to
  wire an agent into config generation, and the traps that have cost real runs.
  `docs/advanced.md` keeps its short conceptual introduction and links to it.


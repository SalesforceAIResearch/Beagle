# OSWorld-V2 plugin

The `osworld-v2` benchmark (`beagle/benchmarks/osworld_v2`) runs the OSWorld-V2 tree's own
multi-environment runner against cloud guests and scores each episode from the runner's
`result.txt`. Beagle launches the runner, checks the evolvee before any guest starts, and writes
sidecars next to the native output; it never rewrites the native per-episode files.

The plugin also answers DarwinX's seams (`OSWorldEvolveHooks`, every `EvolveHooks` method: edit
lint, scores, infra signals, proposer traces, lane scopes, run identity, ...). DarwinX core never
imports the plugin: it resolves the hooks from the campaign's `benchmark` block.

## 1. Requirements

| item | where it is configured |
|---|---|
| An OSWorld-V2 checkout with its own virtualenv. Beagle reads it and never edits it. | `data[0].options.tree`, `.python`, `.tasks_file`, `.cache_dir` |
| **Your own** guest image of the OSWorld-V2 desktop in your cloud account, and a region. Beagle ships no image and names none. | `options.snapshot_name`, `options.region`, `options.provider_name` |
| Cloud credentials for the runner to start and stop guests | your provider's standard credential chain |
| The guest login password of that image | `options.client_password_env` names the variable that holds it |
| Variables the OSWorld-V2 tree reads (`WEBSITE_HOST_SUFFIX`, and `OSWORLD_FILE_BASE_URL` if your tasks fetch files): the tree's task files will not import without them | a mode-600 env file passed with `--env-file` |
| Model credentials for the evolvee's model slots, and for the proposer | env files passed with `--env-file`; the proposer's own file is `evolver.extra_args.claude_code_args.env_file` |
| An evolvee repository you own (an *experiment copy*) | `evolvee.harness.source.repo` / `.ref` / `.dir` |

Keep every credential in a mode-600 file outside the repository. No config holds a key, a
password or a host name.

## 2. The evolvee contract

```
harness/agent.py       # HarnessAgent: the class the native runner instantiates (options.agent)
manifest.yaml          # entry: <module>[:<Class>]; optional models.<slot>.{model_env,base_url_env,api_key_env}
memory/<app>/SKILL.md  # app skills (the skill lane edits these)
memory/HELDOUT.json    # written by DarwinX: the lineage's frozen held-out set
memory/SEEN.json       # written by DarwinX: every task a node in this lineage has seen
env/                   # env lane: env/*.patch against harness/, env/test_*.py reproductions
```

Three overlays are registered (`beagle/agents/`): `opengcua`, `vanilla`, `agent-s3`.
Each reads its own `harness_trace.json` into the four token buckets (`TaskResult.tokens`), and
every episode gets an ATIF `agent/trajectory.json` converted from the runner's `traj.jsonl`
after the job. `agent-s3` records no cache-creation tokens (`cache_write` is 0). To add a
harness, subclass `beagle/agents/_osworld_overlay.py` and register a name.

Before any guest starts, the plugin imports the manifest's `entry` module from the checkout with
the benchmark's python and checks that every model slot's variables are set (values are never
printed). A failure is reported as "evolvee import failed" / "model slot ... is empty", and the job
does not start.

## 3. Config

Templates in [`examples/osworld_v2/`](../../examples/osworld_v2/):

- `evaluate.yaml`: score one evolvee commit on a task list (k samples each), e.g. a held-out check.
- `evolve_skill_lane.yaml`: DarwinX on the skill lane (`memory/<app>/SKILL.md`), proposer sandbox on.
- `evolve_env_lane.yaml`: DarwinX on the env lane (`env_rate: 1.0`), proposer sandbox off.

Benchmark options worth knowing:

| option | meaning |
|---|---|
| `num_envs` | guests in parallel for this job; refused above `vm_cap` minus one kept guest |
| `vm_cap` | guests you may run at once on this host (default 16) |
| `memory_enabled`, `memory_dir` | whether the harness reads `memory/` and where it is inside the evolvee |
| `watcher` | the triage module (`beagle/benchmarks/osworld_v2/osw_watch.py`) |
| `watcher_dead_min`, `watcher_cap_min` | when an episode with no output counts as dead; the per-episode cap |
| `priority_tasks` | run these first; the launcher's overlap check reads them as the claimed tasks |
| `env_gate_python` | the interpreter that runs `env/test_*.py` against each harness (env lane) |
| `code_lane_deny` | path prefixes the code lane may not change (default `harness/opengcua/`) |
| `teacher_harvest` | optional `harvest.tsv` to append passing episodes to (off when unset) |

## 4. Launch

```bash
scripts/osworld_v2/launch_evolve.sh <config> [--evaluate] [--resume] [--dry-run] [--pin] \
    [--env-file <path>]... [--vm-ledger <path>] [--launch-branch <branch>] [--python <path>]
```

`--python` is the interpreter beagle runs under (default `<repo>/.venv/bin/python`, else `python3`).

The checks run in order; the first failure is the last line printed and nothing has started:

- **A. env files**: each `--env-file` must be mode 600; it is sourced, and only its variable count is printed.
- **B. config**: tracked by git and unmodified.
- **C. `--launch-branch`**: HEAD must be reachable from that local branch.
- **D. `--pin`**: re-run from a detached worktree at HEAD (`../beagle-runs/<sha12>`), so a later
  commit to your tree does not change a running job's code; the launcher prints where `beagle`
  imports from.
- **E. preflight** (`python -m beagle.benchmarks.osworld_v2.preflight`): the benchmark resolves
  `OSWorldEvolveHooks`; the tree, its python and the task list exist; the password variable is set;
  `num_envs` plus every running beagle evolve/evaluate or runner process's `num_envs` is within
  the cap (a neighbour on the same run dir, the same `state.db`, or overlapping claimed tasks of the
  same evolvee refuses; a neighbour's count missing from its command line and config is read from
  the `--vm-ledger` file); disk holds 40 MB per remaining episode plus 3 GB.
- **F. plan**: `beagle <mode> --dry-run` (config validation; for evolve, the resolved hooks).
- **G. launch**: `nohup beagle <mode>`, logging to `<run dir>/launch.log`; the commit is written to
  `<run dir>/beagle_commit.txt`. `--dry-run` stops before this step.

## 5. Reading a run

Per job, the native runner's tree is kept as is under `native/`; Beagle adds `seen.json`,
`instance.txt` per episode, `stall_counts.json`, `watcher.sha256`, and per episode
`agent/trajectory.json` (ATIF). `run.json` carries per-task tokens and, per benchmark,
`num_unmeasured` (episodes with no score: infra, never counted as a zero).

Plugin commands (none is a core CLI entry):

- `python beagle/benchmarks/osworld_v2/osw_watch.py <results dir> --once`: triage view (`DEAD`,
  `OVERCAP`, `FAST0`, `ZERO`, `REGRESS`, `ERR`, `INTEG`).
- `python -m beagle.benchmarks.osworld_v2.void_infra <results root> [--apply] [--gate CAMPAIGN NODE]`:
  void episodes whose grading hit an infra failure, and recompute a node's gate record.
- `python -m beagle.benchmarks.osworld_v2.tasks_report <config> [--write]`: the lineage's TASKS.json.
- `python -m beagle.benchmarks.osworld_v2.regate --config <config> --node <id> [--candidate <commit>]`:
  re-run only the env gate of a stored node.

## 6. Differences from upstream DarwinX

The OSWorld-V2 templates turn on DarwinX fields that are off by default (each is documented in
[`../darwinx-configuration.md`](../darwinx-configuration.md#osworld-v2-integration-fields)):
`gate_basis: task_mean` with `final_keep_rule: claimed` and `gate_tolerance: parent_sd`,
`canary_escalate_k` / `escalate_claimed`, `rerun_allzero_parent_min`, `claim_active_failing_only`,
`near_miss_repair`, `step_error_tolerance`, `lineage_history`, `self_contrast_traces`,
`failing_claimed_traces`, `infra_abort_rate`, `proposer_sandbox`, `task_id_match: token`, and
`prompt_dir` pointing at the plugin's prompts. **These were validated only on OSWorld-V2**;
with every field at its default, DarwinX behaves as upstream (a golden replay pins it).

## 7. Integrity rules the plugin enforces

- The proposer never sees grader material: evaluator files, `eval.log`, `result.json`, results
  trees and the hidden host paths are outside its sandbox, a read of any of them rejects the
  iteration, and the prompt states these rules.
- A `SKILL.md` may not contain task ids, run paths, grader strings, or text copied from a claimed
  task's instruction (`edit_lint.py`); the same rules are printed in the proposer's prompt.
- Held-out tasks are frozen per lineage and never reach the proposer (not as claimed tasks,
  canaries, teachers, or lineage history).

## 8. Cost notes

The OpenGCUA harness as shipped sets a `cache_control` breakpoint near the end of the
conversation, but the prefix it sends is not the same from one turn to the next, so each turn
rewrites the whole context into the prompt cache; harness authors should cache only a prefix that
stays the same across turns (system prompt, tool definitions) or turn `cache_control` off.

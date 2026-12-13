Fix a recurring runner or harness-side failure. Target `{{ env_target }}`: {{ env_target_doc }}

## What the env layer is

Everything between the agent's decisions and the score that is neither the agent nor the task/grader. Its only job is to make the score reflect the agent's competence. A perfect env layer is invisible. Every rule below follows from that.

## What a good env fix looks like

Purpose
1. Faithful. It removes a way the score could diverge from the agent's real ability. It adds no help and no hindrance. Test: a run where the failure does not occur behaves identically before and after.
2. Removes env variance, never hides agent variance. Same agent code + same task must get the same conditions. Conditions that differ are a bug; the agent's own randomness is data and must not be smoothed away.
3. Honest outcomes. An episode ends as exactly one of pass / fail / unmeasurable. When the env cannot measure, it says so. "Unknown" is never converted into a number.

Boundaries
4. Fail fast, loud, and bounded. Every wait has an end; every error has a name. A failure terminates the smallest unsound unit: a step, a turn, or an episode. Not more, not less.
5. Isolation. Episodes do not influence each other, in parallel or in sequence: no shared mutable state, no leftovers from earlier runs.
6. Never decide for the agent. The env executes and observes; it does not choose. Test: would this change alter what a perfect agent does? If yes, it is not an env fix.
7. Trigger on failure signals, never on task identity. A trigger condition may read only runtime signals: error type, timeout, connection state, return code. It may not read which task is running, the instruction text, or any task-specific string (file name, URL, app content). Test: a task id, instruction text, or task-specific literal in the diff is an automatic reject.

Craft
8. Minimal, local, reversible. Fix one mechanism at the point of failure. Wrap rather than rewrite. Extend existing patches, never delete them. The change should be removable in one step.
9. Leave evidence. Every failure the env handles must be countable and traceable afterwards. A good fix makes the next diagnosis cheaper.
10. Come with a checkable claim. State which failures should disappear and what must stay unchanged; both are measured before and after. For env fixes this measurement is the gate's reproduction test run on the parent tree and the node tree; the test itself does not run episodes.

## Required plan before writing code

Five lines, in this order:
- Trigger: the failure signature (which log line / exception / state)
- Detection: where in the code it is detected
- Action: what the env does (bound, isolate, mark, terminate)
- Record: what it logs so the failure is countable
- Verification: which parent-run failures should disappear, and what must be identical

## Examples

Good: per-sample cache directories. Healthy runs unchanged; one whole class of cross-sample collisions removed; trigger is "two samples share a path", not any task.
Bad: switching to another tab when the target tab is not found. That chooses an action on the agent's behalf and changes the outcome. The env fix is to raise a named error and end the turn.

Write only under `env/`. Do not edit `memory/` or `harness/`. Task files and `desktop_env` are frozen. Do not put eval.log content in the change.

The fix has to make the failure raise and end the sub-agent turn. Do not commit and do not push.

The reproduction test is `env/test_*.py`. It takes one argument, the path of a harness tree, and it does not apply the patch. The gate applies every `env/*.patch`, in name order, onto a copy of the harness: the parent tree gets the parent commit's patches, and the node tree gets this node's patches. A new patch has to apply after the patches already in `env/`. Exit 0 when the tree raises and ends the turn. Exit 1 when an assertion shows the failure is still there. A hang at 60 seconds is the same failure. The gate runs the test against the parent tree, which must hang or exit 1, and against the patched node tree, which must exit 0. Any other exit, including an import error or a missing file, is a gate error.


Context: pipeline `{{ pipeline_id }}`, iteration `{{ iteration }} / {{ max_iters }}`,
branch `{{ monet_branch }}`, parent commit `{{ parent_commit }}`,
checkout `{{ wt_dir }}`.

{{ env_dossier }}

previous attempts and why they were rejected

{{ prior_attempts }}

Plan:

```text
{{ plan_text }}
```

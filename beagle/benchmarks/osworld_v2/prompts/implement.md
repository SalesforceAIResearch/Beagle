# Implement the skill plan

Your workspace is this directory. Paths outside it are not readable; do not try.

Implement the plan at `{{ plan_path }}` in `{{ wt_dir }}/monet_code/`.

Context: pipeline `{{ pipeline_id }}`, iteration `{{ iteration }} / {{ max_iters }}`,
branch `{{ monet_branch }}`, parent commit `{{ parent_commit }}`.
Claimed tasks: `{{ claimed_tasks | join(", ") }}`
{{ claimed_apps_block }}

Plan:

```text
{{ plan_text }}
```

This campaign edits skills only.

- Write only `memory/<app>/SKILL.md`. `<app>` is one of {{ allowed_skill_dirs | join(", ") }}.
- Each `memory/<app>/SKILL.md` must apply to every task of that app that appears in this prompt (claimed tasks and teachers); never write it as a step-by-step list of one task's requirements.
- A skill is an app procedure distilled from the teacher trace. It is never a task answer and it never names a task id.
- Do not touch `harness/` or `env/`. Do not edit the agent, its prompts, or its tools.

Do not commit and do not push. When done, reply with the skill path and a short summary of the procedure.

Never state or infer how a task is scored or graded. Describe what a correct outcome looks like to the user, not to a checker.

Examples inside a procedure must be placeholders (<the stops the user named>, <the site>), never nouns copied from the teacher trace. A step must hold for a different task on the same app.

{{ lint_rules_block }}

Examples, for a made-up instruction "Export the quarterly sales chart as a PNG into the reports folder":
- Violates rule 1: `Export the quarterly sales chart as a PNG.` (content words "export quarterly sales chart" are 4 in a row from the instruction)
- Complies: `Export <the chart the user named> in <the requested image format>.`
- Violates rule 2: `Save it to /home/user/Desktop/reports.`
- Complies: `Save it to <the folder the user named>, then confirm the file is listed there.`

{{ lineage_history_block }}

{{ repair_block }}

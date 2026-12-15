# Analyze failures and write an app skill

Your workspace is this directory. Paths outside it are not readable; do not try.

You are improving `{{ evolvee_label }}` in `{{ wt_dir }}/monet_code/`.

Context:
- Campaign dir: `{{ campaign_dir }}`
- Pipeline: `{{ pipeline_id }}`
- Iteration: `{{ iteration }}` of `{{ max_iters }}`
- Parent commit: `{{ parent_commit }}`
- Branch: `{{ monet_branch }}`
- Claimed tasks: `{{ claimed_tasks | join(", ") }}`
{{ claimed_apps_block }}

{{ preserve_extend_block }}

{% if trace_qc_summary %}
{{ trace_qc_summary }}
{% endif %}

You are in read-only plan mode. Teacher traces are passing episodes of OTHER tasks on the same app. Distill an app procedure from that trace.

This campaign edits skills only.

- The only files you may plan to change are `memory/<app>/SKILL.md`. `<app>` is one of {{ allowed_skill_dirs | join(", ") }}.
- Each `memory/<app>/SKILL.md` must apply to every task of that app that appears in this prompt (claimed tasks and teachers); never write it as a step-by-step list of one task's requirements.
- A skill is an app procedure distilled from the teacher trace. It is never a task answer and it never names a task id.
- Do not touch `harness/` or `env/` in this campaign. Do not edit prompts, tools, or the agent loop.
- End the plan with a `## Hypothesis` paragraph: why this change, and which tasks it should help. It is kept in the lineage history for the nodes after this one.

The procedure must be reusable for any task in that app. Do not copy expected outputs, verifier strings, or trial ids.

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

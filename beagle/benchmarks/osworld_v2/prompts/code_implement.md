# Fix harness adapter glue

The planner prompt and the screenshot disagree.

Theme: {{ code_theme }}

Read turns 1-10 of each trace listed in `{{ code_trace }}`.

Write only under `harness/`. Do not edit `harness/opengcua/`. That tree is vendored. Change adapter and prompt-facing glue only. Do not edit `memory/` or `env/`. Do not commit and do not push.

Context: pipeline `{{ pipeline_id }}`, iteration `{{ iteration }} / {{ max_iters }}`,
branch `{{ monet_branch }}`, parent commit `{{ parent_commit }}`,
checkout `{{ wt_dir }}`.

previous attempts and why they were rejected

{{ prior_attempts }}

Plan:

```text
{{ plan_text }}
```

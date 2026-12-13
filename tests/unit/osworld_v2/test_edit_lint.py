"""edit_lint: formula patterns are skill text, not harness or env code."""
from __future__ import annotations

import unittest

from beagle.benchmarks.osworld_v2.edit_lint import (
    disclosure_line,
    claimed_apps_block,
    assemble_failing_traces,
    format_failing_traces,
    format_trace_stats,
    lint_diff,
    lint_env,
    render_skill_teacher_block,
    render_trace_stats,
    _task_instruction,
    traces_from_prompt,
    with_disclosure_front_matter,
)


def _diff(path: str, line: str) -> str:
    return (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -1 +1 @@\n"
        f"+{line}\n"
    )


class EditLintTests(unittest.TestCase):
    def test_clamp_in_harness_passes(self) -> None:
        diff = _diff(
            "harness/agent.py",
            "px = min(max(round(float(x)), 0), image.width - 1)",
        )
        self.assertEqual(lint_diff(diff), [])

    def test_clamp_in_env_passes(self) -> None:
        diff = _diff(
            "env/foo.py",
            "px = min(max(round(float(x)), 0), image.width - 1)",
        )
        self.assertEqual(lint_env(diff), [])

    def test_formula_in_skill_rejects(self) -> None:
        diff = _diff(
            "memory/mail/SKILL.md",
            "Graders often score min(repo, deployed)",
        )
        reasons = lint_diff(diff)
        self.assertTrue(reasons)
        self.assertTrue(any("SKILL.md" in reason for reason in reasons))

    def test_min_formula_without_grader_word_still_rejects_skill(self) -> None:
        diff = _diff("memory/mail/SKILL.md", "min(repo, deployed)")
        reasons = lint_diff(diff)
        self.assertTrue(any("min(" in reason for reason in reasons))

    def test_skill_md_task_id_or_run_path_is_rejected(self) -> None:
        reasons = lint_diff(_diff(
            "memory/wps/SKILL.md",
            "disclosure: 066 /tmp/tasks/066__s0/traj.jsonl",
        ))
        self.assertTrue(reasons)
        self.assertTrue(any("task id" in reason or "run path" in reason for reason in reasons))
        clean = lint_diff(_diff("memory/wps/SKILL.md", "Open the deck and check the title style."))
        self.assertEqual(clean, [])

    def test_provenance_sidecar_is_exempt(self) -> None:
        reasons = lint_diff(_diff(
            "memory/wps/PROVENANCE.json",
            '{"task": "066", "path": "/tmp/tasks/066__s0/traj.jsonl"}',
        ))
        self.assertEqual(reasons, [])

    def test_skill_body_task_id_still_rejects(self) -> None:
        reasons = lint_diff(_diff("memory/wps/SKILL.md", "copy task 066 from the trace"))
        self.assertTrue(any("task id" in reason for reason in reasons))

    def test_harness_still_rejects_grader_strings_and_task_ids(self) -> None:
        self.assertTrue(lint_diff(_diff("harness/agent.py", "open('result.txt')")))
        self.assertTrue(lint_diff(_diff("harness/agent.py", "see eval.log")))
        self.assertTrue(lint_diff(_diff("harness/agent.py", "task 073 failed")))
        self.assertTrue(lint_env(_diff("env/foo.py", "the evaluator returns 0")))


if __name__ == "__main__":
    unittest.main()


class TraceStatsTests(unittest.TestCase):
    def test_synthetic_54_step_traj(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / "job"
            episode = job / "tasks" / "054"
            episode.mkdir(parents=True)
            (root / "task_054.py").write_text(
                "class T:\n    instruction = (\n        \"Schedule the review.\"\n    )\n"
            )
            lines = []
            for i in range(1, 54):
                thought = ("thought %d " % i) + ("pad " * 80)
                lines.append(json.dumps({
                    "step_num": i,
                    "action_timestamp": "t%d" % i,
                    "action": "pyautogui.click(%d, %d)" % (i, i + 10),
                    "response": thought + "\n<code>\npyautogui.click(%d, %d)\n</code>" % (i, i + 10),
                    "screenshot_file": "step_%d.png" % i,
                    "done": False,
                }))
            lines.append(json.dumps({
                "step_num": 54,
                "action_timestamp": "t54",
                "action": "DONE",
                "response": "I finished by saving the document.",
                "screenshot_file": "step_54.png",
                "done": True,
            }))
            traj = episode / "traj.jsonl"
            traj.write_text("\n".join(lines) + "\n")
            (episode / "result.txt").write_text("0.25\n")
            (episode / "eval.log").write_text("GRADER_SENTINEL_TOKEN\n")
            second = job / "tasks" / "054__s1"
            second.mkdir()
            (second / "traj.jsonl").write_text(json.dumps({
                "step_num": 1, "action": "DONE", "response": "second sample finished", "done": True,
            }) + "\n")
            (second / "result.txt").write_text("0.1\n")
            third = job / "tasks" / "054__s2"
            third.mkdir()
            (third / "traj.jsonl").write_text(json.dumps({
                "step_num": 1, "action": "DONE", "response": "THIRD_SAMPLE_MARKER", "done": True,
            }) + "\n")
            (third / "result.txt").write_text("0\n")
            rows = [
                ("054", "054", 0.25, str(traj)),
                ("054", "054__s1", 0.1, str(second / "traj.jsonl")),
                ("054", "054__s2", 0.0, str(third / "traj.jsonl")),
            ]
            text = format_failing_traces(rows, task_root=root)
            self.assertIn("Schedule the review.", text)
            self.assertNotIn("GRADER_SENTINEL_TOKEN", text)
            self.assertNotIn("eval.log", text)
            self.assertNotIn("THIRD_SAMPLE_MARKER", text)
            self.assertIn("I finished by saving the document.", text)
            self.assertIn("score: 0.25", text)
            for i in range(1, 54):
                self.assertIn("%d click %d, %d" % (i, i, i + 10), text)
            self.assertIn("54 DONE", text)
            for i in range(40, 55):
                self.assertIn("step %d" % i, text)
            section = text.split("#### task 054 sample 054\n", 1)[1].split("\n\n#### ", 1)[0]
            self.assertLessEqual(len(section), 12000)
            report = render_trace_stats(
                text, [job], ["054"], prompt_bytes=len(text.encode()),
                usage={"inputTokens": 4321},
            )
            self.assertIn("per_trace_char_cap=12000", report)
            self.assertIn("verbatim_steps=15", report)
            self.assertIn("total_block_cap=80000", report)
            self.assertIn("total_steps=54", report)
            self.assertIn("steps_included=54", report)
            self.assertIn("included_window=40-54", report)
            self.assertIn("cap_hit=no", report)
            self.assertIn("failure_step=53", report)
            self.assertIn("failure_step_in_window=yes", report)
            self.assertIn("cap_hit=yes sample_cap", report)
            self.assertIn("analyze_prompt_bytes=%d" % len(text.encode()), report)
            self.assertIn("analyze_input_tokens=4321", report)

    def test_block_stays_under_the_hard_cap(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / "job"
            rows = []
            for n in range(24):
                task = "2%02d" % n
                episode = job / "tasks" / task
                episode.mkdir(parents=True)
                lines = []
                for i in range(1, 54):
                    lines.append(json.dumps({
                        "step_num": i,
                        "action": "pyautogui.click(%d, %d)" % (i, i + 3),
                        "response": ("thought %d " % i) + ("pad " * 400),
                        "screenshot_file": "s.png",
                        "done": False,
                    }))
                lines.append(json.dumps({
                    "step_num": 54, "action": "DONE", "response": "done " + task, "done": True,
                }))
                traj = episode / "traj.jsonl"
                traj.write_text("\n".join(lines) + "\n")
                (episode / "result.txt").write_text("0\n")
                rows.append((task, task, 0.0, str(traj)))
            text = format_failing_traces(rows, task_root=root)
            self.assertLessEqual(len(text), 80000)
            self.assertLess(text.count("#### task"), len(rows))
            self.assertNotIn("eval.log", text)

    def test_missing_observation_is_none_not_a_screenshot(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            episode = Path(tmp) / "job" / "tasks" / "054"
            episode.mkdir(parents=True)
            (episode / "traj.jsonl").write_text(json.dumps({
                "step_num": 1,
                "action": "pyautogui.click(1, 2)",
                "response": "I click the only button on the page for this step.",
                "screenshot_file": "step_1_SHOULD_NOT_APPEAR.png",
                "done": True,
            }) + "\n")
            (episode / "result.txt").write_text("0\n")
            text = format_failing_traces([
                ("054", "054", 0.0, str(episode / "traj.jsonl")),
            ])
            self.assertIn("observation: (none)", text)
            self.assertNotIn("SHOULD_NOT_APPEAR", text)

    def test_shrink_drops_observation_before_thoughts(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            episode = Path(tmp) / "job" / "tasks" / "054"
            episode.mkdir(parents=True)
            lines = []
            marker = "THOUGHT_KEPT_" + ("m" * 180)
            for i in range(1, 21):
                lines.append(json.dumps({
                    "step_num": i,
                    "action": "pyautogui.click(%d, %d)" % (i, i),
                    "response": marker,
                    "action_result": "OBS_" + ("y" * 3000),
                    "done": i == 20,
                }))
            (episode / "traj.jsonl").write_text("\n".join(lines) + "\n")
            (episode / "result.txt").write_text("0\n")
            text = format_failing_traces([
                ("054", "054", 0.0, str(episode / "traj.jsonl")),
            ])
            section = text.split("#### task 054 sample 054\n", 1)[1]
            self.assertLessEqual(len(section), 12000)
            self.assertIn(marker[:160], section)
            for line in section.splitlines():
                if line.startswith("thought:"):
                    self.assertGreaterEqual(len(line), len("thought: ") + 160)
                if line.startswith("observation:"):
                    self.assertLess(len(line), 500)

    def test_teachers_are_same_app_and_not_the_claimed_task(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "task_018.py").write_text(
                "class T:\n    related_apps = ['calendar']\n"
                "    instruction = (\n        \"Schedule the review.\"\n    )\n"
            )
            (root / "task_043.py").write_text(
                "class T:\n    related_apps = ['calendar']\n"
                "    instruction = (\n        \"Book a different meeting.\"\n    )\n"
            )
            (root / "task_099.py").write_text(
                "class T:\n    related_apps = ['gimp']\n"
                "    instruction = (\n        \"Edit a photo.\"\n    )\n"
            )

            def trace(task, marker):
                path = root / (task + ".md")
                path.write_text(
                    "# task " + task + "\n"
                    "instruction: do " + task + "\n\n"
                    "## step 1\n"
                    "> [thinking] " + marker + "\n"
                    "```\n"
                    "{\"tool\": \"bash\", \"args\": {\"command\": \"ls\"}}\n"
                    "```\n"
                    "observation: listed\n\n"
                    "## step 2\n"
                    "> [thinking] finished " + task + "\n"
                    "```\n"
                    "{\"tool\": \"finish\", \"args\": {}}\n"
                    "```\n"
                )
                return path

            rows = [
                ("018", "harvest", 1.0, trace("018", "CLAIMED_ANSWER_KEY")),
                ("043", "harvest", 1.0, trace("043", "OTHER_APP_PASS")),
                ("099", "harvest", 1.0, trace("099", "UNRELATED_APP")),
            ]
            text, ids = render_skill_teacher_block(["018"], rows, task_root=root)
            self.assertEqual(ids, ["043"])
            self.assertIn("OTHER_APP_PASS", text)
            self.assertNotIn("CLAIMED_ANSWER_KEY", text)
            self.assertNotIn("UNRELATED_APP", text)
            self.assertLessEqual(len(text), 40000)
            self.assertIn("steps:", text)
            self.assertIn("last 15 steps:", text)
            empty, none_ids = render_skill_teacher_block(
                ["018"], [rows[0]], task_root=root,
            )
            self.assertEqual(none_ids, [])
            self.assertEqual(empty, "")
            report = render_trace_stats("", [], ["018"], prompt_bytes=0, teacher_tasks=ids)
            self.assertIn("teacher_tasks=043", report)
            report_none = render_trace_stats("", [], ["018"], prompt_bytes=0, teacher_tasks=[])
            self.assertIn("teacher_tasks=none", report_none)


class InstructionExtractionTests(unittest.TestCase):
    def test_task_018_instruction(self) -> None:
        # Shaped like a real task file: concatenated literals, escaped quotes, and the
        # closing parenthesis at 8 spaces after a trailing-space line.
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "task_018.py").write_text(
                "class Task018(BaseTask):\n"
                "    # Converted from evaluation_examples/examples/018.json\n"
                '    id = "018"\n'
                "    instruction = (\n"
                '        "Book the first free one-hour slot next week with Dr. Example "\n'
                '        "(someone@example.com) next week. Add an entry titled "\n'
                '        "\\"Meeting with Example\\". Note: a reply arrives within five minutes." \n'
                "        )\n"
                "    related_apps = ['mailhub', 'calendar']\n"
            )
            text = _task_instruction("018", root)
        self.assertTrue(text.startswith(
            "Book the first free one-hour slot next week"
        ))
        self.assertIn('"Meeting with Example"', text)
        self.assertIn("someone@example.com", text)

    def test_eight_space_close_and_json_fallback(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "task_077.py").write_text(
                "class T:\n"
                "    instruction = (\n"
                '        "Book the room named \\"East\\"."\n'
                "        )\n"
            )
            self.assertEqual(
                _task_instruction("077", root),
                'Book the room named "East".',
            )
            (root / "task_078.py").write_text(
                "class T:\n"
                "    # Converted from examples/078.json\n"
                "    related_apps = ['os']\n"
            )
            (root / "examples").mkdir()
            (root / "examples" / "078.json").write_text(json.dumps({
                "id": "078",
                "instruction": "From the json fallback.",
            }))
            self.assertEqual(
                _task_instruction("078", root),
                "From the json fallback.",
            )


    def test_vanilla_name_input_action(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode = root / "job" / "tasks" / "084"
            episode.mkdir(parents=True)
            steps = [
                {
                    "step_num": 1,
                    "action": {"name": "plan", "input": {"items": [
                        {"id": "read_spec", "text": "Read processing_spec.txt", "status": "pending"},
                    ]}},
                    "response": "I will read the spec.",
                },
                {
                    "step_num": 2,
                    "action": {"name": "bash", "input": {
                        "command": "cd /home/user/Desktop && cat regions.txt",
                    }},
                    "response": "Listing the desktop.",
                },
                {
                    "step_num": 3,
                    "action": {"name": "str_replace_based_edit_tool", "input": {
                        "command": "str_replace",
                        "path": "/home/user/Desktop/telephone_autopan.jsfx",
                        "old_str": "TODO: clamp",
                        "new_str": "clamped",
                    }},
                    "response": "Patching the effect.",
                },
                {
                    "step_num": 4,
                    "action": {"name": "finish", "input": {"reason": "Rendered the flac."}},
                    "response": "The render is done.",
                },
                {
                    "step_num": 5,
                    "action": {
                        "action_space": "pyautogui",
                        "action_type": "DONE",
                        "raw_response": "[harness status=done]",
                    },
                    "response": "",
                },
            ]
            traj = episode / "traj.jsonl"
            traj.write_text("".join(json.dumps(step) + "\n" for step in steps))
            (episode / "result.txt").write_text("0.4\n")
            text = format_failing_traces(
                [("084", "084", 0.4, str(traj))], task_root=root,
            )
        self.assertIn("1 plan Read processing_spec.txt", text)
        self.assertIn("2 bash cd /home/user/Desktop && cat regions.txt", text)
        self.assertIn(
            "3 str_replace_based_edit_tool str_replace /home/user/Desktop/telephone_autopan.jsfx",
            text,
        )
        self.assertIn("4 finish Rendered the flac.", text)
        self.assertIn("5 DONE", text)
        self.assertNotIn("\n1 action", text)
        self.assertNotIn("\n2 action", text)
        self.assertNotIn("\n3 action", text)
        self.assertNotIn("TODO: clamp", text)


    def test_claimed_apps_block_is_the_task_assignment(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "task_018.py").write_text(
                "class T:\n    related_apps = [\"mailhub\", \"calendar\"]\n"
            )
            (root / "task_029.py").write_text(
                "class T:\n    related_apps = [\"chrome\", \"vscode\"]\n"
            )
            text = claimed_apps_block(["018", "029"], root)
        self.assertIn("- 018: mailhub, calendar", text)
        self.assertIn("- 029: chrome, vscode", text)

    def test_nonmonotonic_terminal_uses_position(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode = root / "job" / "tasks" / "084"
            episode.mkdir(parents=True)
            steps = []
            for i in range(1, 4):
                steps.append({
                    "step_num": i,
                    "action": {"name": "bash", "input": {"command": "echo %d" % i}},
                    "response": "thought %d" % i,
                })
            steps.append({
                "step_num": 1,
                "action": {
                    "action_type": "DONE",
                    "raw_response": "[harness status=done]",
                },
                "response": "",
            })
            traj = episode / "traj.jsonl"
            traj.write_text("".join(json.dumps(step) + "\n" for step in steps))
            (episode / "result.txt").write_text("0\n")
            text = format_failing_traces(
                [("084", "084", 0.0, str(traj))], task_root=root,
            )
            report = render_trace_stats(
                text, [root / "job"], ["084"], prompt_bytes=len(text.encode()),
            )
        self.assertIn("4 DONE", text)
        self.assertNotIn("1 DONE", text)
        self.assertIn("step 4", text)
        self.assertNotIn("step 1\naction: [harness status=done]", text)
        self.assertIn("included_window=1-4", report)
        self.assertIn("failure_step=3", report)


    def test_alias_and_call_instructions_are_nonempty(self) -> None:
        from beagle.benchmarks.osworld_v2.edit_lint import _instruction_from_source, blank_instructions
        source = (
            "PROJECT = 'ai-healthcare-hw'\n"
            "class T:\n"
            "    base_instruction = (\n"
            "        'Do the healthcare project '\n"
            "        f'named {PROJECT}.'\n"
            "    )\n"
            "    instruction = base_instruction\n"
        )
        text = _instruction_from_source(source)
        self.assertIn("healthcare project", text)
        self.assertIn("ai-healthcare-hw", text)
        joined = (
            "class T:\n"
            "    instruction = (\n"
            "        'Fix the calendar.'\n"
            "        + 'Keep the titles.'\n"
            "    )\n"
        )
        calendar = _instruction_from_source(joined)
        self.assertIn("Fix the calendar.", calendar)
        self.assertIn("Keep the titles.", calendar)
        self.assertEqual(blank_instructions({"072": "", "084": "Do it"}), ["072"])

    def test_info_stdout_is_the_observation(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode = root / "tasks" / "084"
            episode.mkdir(parents=True)
            step = {
                "step_num": 1,
                "action": {"name": "bash", "command": "echo hello-from-command"},
                "info": {"stdout": "hello-from-stdout"},
                "response": "ran it",
            }
            traj = episode / "traj.jsonl"
            traj.write_text(json.dumps(step) + "\n")
            text = format_failing_traces(
                [("084", "084", 0.0, str(traj))],
                instructions={"084": "Build the teaser."},
            )
        self.assertIn("instruction: Build the teaser.", text)
        self.assertIn("hello-from-stdout", text)
        self.assertNotIn("observation: (none)", text)
        self.assertIn("echo hello-from-command", text)

    def test_selection_headers_match_the_stats_list(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from beagle.benchmarks.osworld_v2.edit_lint import (
            assemble_failing_traces, format_trace_stats, selection_headers, included_samples,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for name in ("072__s0", "072__s1", "072__s2"):
                episode = root / "tasks" / name
                episode.mkdir(parents=True)
                episode.joinpath("traj.jsonl").write_text(json.dumps({
                    "step_num": 1, "action": "DONE", "response": name,
                }) + "\n")
                rows.append(("072", name, 0.0, str(episode / "traj.jsonl")))
            text, pieces = assemble_failing_traces(
                rows, instructions={"072": "Finalize the paper."},
            )
            stats = format_trace_stats(text, pieces, prompt_bytes=10, teacher_tasks=["001"])
        self.assertEqual(selection_headers(text), included_samples(pieces))
        self.assertEqual(selection_headers(text), [("072", "072__s0"), ("072", "072__s1")])
        self.assertIn("sample=072__s2", stats)
        self.assertIn("included=no", stats)
        self.assertIn("instruction: Finalize the paper.", text)

    def test_allowed_dirs_keep_literals_and_multi_apps(self) -> None:
        import tempfile
        from pathlib import Path
        from beagle.benchmarks.osworld_v2.edit_lint import allowed_skill_dirs, missing_skill_coverage
        with tempfile.TemporaryDirectory() as tmp:
            memory = Path(tmp)
            skill = memory / "vscode"
            skill.mkdir()
            (skill / "SKILL.md").write_text("edit\n")
            claimed = {"084": ["vs_code", "reaper"], "072": ["chrome"]}
            allowed = allowed_skill_dirs(claimed, memory)
            self.assertEqual(allowed, ["vscode", "vs_code", "reaper", "chrome", "multi_apps"])
            self.assertEqual(
                missing_skill_coverage(claimed, {"vscode"}, memory),
                [("072", ["chrome", "multi_apps"])],
            )



    def test_named_instruction_is_not_empty(self) -> None:
        # Three task-file shapes where `instruction` is not a literal: a class-level name,
        # a concatenation with a static helper call, and an f-string over a module constant.
        import tempfile
        from pathlib import Path

        files = {
            "072": (
                "class Task072(BaseTask):\n"
                "    _base_instruction = (\n"
                '        "You are a reviewer. "\n'
                '        "Finish the summary section."\n'
                "    )\n"
                "    instruction = _base_instruction\n"
                '    related_apps = ["chrome"]\n'
            ),
            "043": (
                "def _hours_instruction() -> str:\n"
                '    return "Normal hours are 09:00-17:00. "\n'
                "\n"
                "class Task043(BaseTask):\n"
                "    instruction = (\n"
                '        "I\'m a team lead. Fix the calendar. "\n'
                "        + _hours_instruction()\n"
                '        + "Keep the recurring meetings."\n'
                "    )\n"
            ),
            "026": (
                'PROJECT_NAME = "example-project"\n'
                "\n"
                "class Task026(BaseTask):\n"
                "    base_instruction = (\n"
                '        "I am finishing a demo about sorting. "\n'
                "        f\"Push it as a new repository named '{PROJECT_NAME}'.\"\n"
                "    )\n"
                "    instruction = base_instruction\n"
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for task, body in files.items():
                (root / f"task_{task}.py").write_text(body)
            for task, start in (
                ("072", "You are a reviewer"),
                ("043", "I'm a team lead"),
                ("026", "I am finishing a demo"),
            ):
                got = _task_instruction(task, root)
                self.assertTrue(got.startswith(start), (task, got[:40]))

    def test_info_observation_and_action_fields(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode = root / "job" / "tasks" / "084"
            episode.mkdir(parents=True)
            steps = [
                {
                    "step_num": 1,
                    "action": {"name": "plan", "input": {"items": [{"text": "Read the spec"}]}},
                    "response": "plan",
                    "info": {"observation": "Plan updated: 0 done"},
                },
                {
                    "step_num": 2,
                    "action": {"name": "agent", "input": {"prompt": "Open REAPER and load the project"}},
                    "response": "agent",
                    "info": {"stdout": "subagent completed"},
                },
                {
                    "step_num": 3,
                    "action": {"name": "bash", "input": {"command": "echo hello-from-bash"}},
                    "response": "bash",
                    "info": {"observation": "total 12 regions.txt"},
                },
                {
                    "step_num": 1,
                    "action": {"action_type": "DONE", "raw_response": "[harness status=done]"},
                    "response": "",
                },
            ]
            traj = episode / "traj.jsonl"
            traj.write_text("".join(json.dumps(step) + "\n" for step in steps))
            (episode / "result.txt").write_text("0\n")
            text = format_failing_traces([("084", "084", 0.0, str(traj))])
        self.assertIn("Read the spec", text)
        self.assertIn("Open REAPER and load the project", text)
        self.assertIn("echo hello-from-bash", text)
        self.assertIn("total 12 regions.txt", text)
        self.assertIn("subagent completed", text)
        self.assertIn("4 DONE", text)
        self.assertNotIn("1 DONE", text)

    def test_stats_headers_match_the_selection(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for name, score in (("072", 0.1), ("072__s1", 0.2), ("072__s0", 0.3)):
                episode = root / "tasks" / name
                episode.mkdir(parents=True)
                traj = episode / "traj.jsonl"
                traj.write_text(json.dumps({
                    "step_num": 1, "action": "echo", "response": "thought",
                }) + "\n")
                (episode / "result.txt").write_text(str(score) + "\n")
                rows.append(("072", name, score, str(traj)))
            text, pieces = assemble_failing_traces(rows)
            stats = format_trace_stats(text, pieces, prompt_bytes=len(text))
        self.assertIn("#### task 072 sample 072\n", text)
        self.assertIn("#### task 072 sample 072__s1\n", text)
        self.assertNotIn("sample 072__s0", text)
        self.assertIn("sample=072 ", stats)
        self.assertIn("sample=072__s1 ", stats)
        self.assertIn("sample=072__s0 ", stats)
        self.assertIn("included=no", stats)

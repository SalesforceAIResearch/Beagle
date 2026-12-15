"""The proposer stage sandbox and its deny-list (``proposer_sandbox``).

Ported from osworld-v2's test_analyze_sandbox, adapted: host trees come from a configured
:class:`Policy` (``sandbox_hide_paths`` / ``sandbox_strip_globs``) on a fake ``/fx/host`` layout
instead of the host's own paths; the bound skill directory and the copied lane trees are
arguments (osworld-v2: ``memory/`` and ``harness/`` + ``env/``). The tests that build a mount
namespace (sudo + unshare) run only as root. Not ported: osworld-v2's cursor ``_stage_home`` /
``_materialize_cursor_home`` delegation (MAIN's cursor HOME handling is unchanged) and its
"one ``meta_agent.run`` call site in pipeline.py" source check (MAIN keeps its call sites;
the sandboxed stages add one).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from beagle.algorithms.darwinx.vendor.evolve import sandbox_enter
from beagle.algorithms.darwinx.vendor.evolve.sandbox import (
    SANDBOX_SETUP_EXIT,
    Policy,
    bind_spec,
    classify_reads,
    command_prefix,
    covered_trees,
    deny_reason,
    files_from_log,
    format_namespace_check,
    hide_paths,
    prepare_sandbox,
    reads_report,
    rewrite_prompt,
    sandbox_stage_effective,
    wrapper_command,
    write_spec,
)
from tests.unit.sandbox_support import HOST, policy

STAGE = "/var/tmp/beagle-proposer-sandboxes/p/iter_1/analyze"
NOT_ROOT = "needs root (sudo -n unshare --mount builds the namespace)"


def _started(key: str, args: dict, subtype: str = "started") -> dict:
    return {"type": "tool_call", "subtype": subtype, "tool_call": {key: {"args": args}}}


class DenyListTests(unittest.TestCase):
    def test_grader_and_tree_paths_are_denied(self) -> None:
        pol = policy()
        denied = {
            "/tmp/episode/eval.log": "eval.log",
            "/tmp/episode/result.json": "result.json",
            f"{HOST}/Bench-V9-v1/evaluation_examples/task_class/task_018.py": "task_py",
            f"{HOST}/beagle/results/smoke/native/result.json": "result.json",
            f"{HOST}/beagle/results/smoke/state.db": "results",
            f"{HOST}/beagle/beagle/algorithms/darwinx/vendor/evolve/pipeline.py": "hidden:beagle",
            f"{HOST}/Bench-V9-v1/desktop_env/metrics/general.py": f"strip_glob:{HOST}/Bench-V9*",
            f"{HOST}/teacher_index/traces/v21/018/trace.md": "hidden:teacher_index",
            f"{HOST}/evolvee/agent-best/harness/agent.py": "hidden:evolvee",
            f"{HOST}/eval_campaigns/v21/scoreboard.txt": "hidden:eval_campaigns",
            f"{HOST}/bench-memory-v1/entries/018.md": f"strip_glob:{HOST}/bench-memory-*",
        }
        for path, reason in denied.items():
            self.assertEqual(deny_reason(path, pol), reason, path)
        self.assertIsNone(deny_reason(f"{STAGE}/memory/SKILL.md", pol))
        self.assertIsNone(deny_reason(f"{STAGE}/context/failing/018/traj.jsonl", pol))

    def test_log_lists_each_opened_file_once(self) -> None:
        event = _started("readToolCall", {"path": "/tmp/episode/eval.log"})
        other = _started("readToolCall", {"path": "/tmp/episode/eval.log"}, subtype="completed")
        skill = _started("readToolCall", {"path": f"{STAGE}/memory/wps/SKILL.md"})
        text = "\n".join(json.dumps(item) for item in (event, dict(event), other, skill))
        opened = files_from_log(text)
        paths = [item["path"] for item in opened]
        self.assertEqual(paths, ["/tmp/episode/eval.log", f"{STAGE}/memory/wps/SKILL.md"])
        report, denies = reads_report("analyze", opened)
        self.assertIn("analyze\t/tmp/episode/eval.log\tDENY\teval.log", report)
        self.assertEqual(denies, [("/tmp/episode/eval.log", "eval.log")])
        self.assertEqual(classify_reads(paths)[1][1], None)

    def test_shell_and_glob_rows_are_verbatim(self) -> None:
        shell = _started("shellToolCall", {"command": "ls -la memory", "workingDirectory": STAGE})
        again = _started("shellToolCall", {"command": "ls -la memory", "workingDirectory": f"{HOST}/beagle"})
        done = _started("shellToolCall", {"command": "ignored", "workingDirectory": "/tmp"}, subtype="completed")
        glob = _started("globToolCall", {"globPattern": "**/SKILL.md", "targetDirectory": f"{HOST}/evolvee"})
        opened = files_from_log("\n".join(json.dumps(item) for item in (shell, again, done, glob)))
        self.assertEqual(opened, [
            {"kind": "shell", "command": "ls -la memory", "workingDirectory": STAGE},
            {"kind": "shell", "command": "ls -la memory", "workingDirectory": f"{HOST}/beagle"},
            {"kind": "glob", "globPattern": "**/SKILL.md", "targetDirectory": f"{HOST}/evolvee"},
        ])
        report, denies = reads_report("analyze", opened, policy())
        self.assertIn(f"analyze\tshell\tls -la memory\t{STAGE}\tok", report)
        self.assertIn(f"analyze\tshell\tls -la memory\t{HOST}/beagle\tDENY\thidden:beagle", report)
        self.assertIn(f"analyze\tglob\t**/SKILL.md\t{HOST}/evolvee\tDENY\thidden:evolvee", report)
        self.assertEqual(denies, [(f"{HOST}/beagle", "hidden:beagle"), (f"{HOST}/evolvee", "hidden:evolvee")])

    def test_edit_rows_and_paths_inside_shell_commands(self) -> None:
        edit = _started("editToolCall", {"path": f"{HOST}/Bench-V9-v1/task_class/task_018.py"})
        shell = _started("shellToolCall", {"command": f"cat {HOST}/beagle/results/x/eval.log",
                                           "workingDirectory": STAGE})
        opened = files_from_log("\n".join(json.dumps(item) for item in (edit, shell)))
        self.assertEqual(opened[0]["kind"], "edit")
        report, denies = reads_report("implement", opened, policy())
        self.assertIn(f"implement\tedit\t{HOST}/Bench-V9-v1/task_class/task_018.py\tDENY\ttask_py", report)
        self.assertIn(f"implement\tshell\tcat {HOST}/beagle/results/x/eval.log", report)
        self.assertIn("DENY\teval.log", report)
        self.assertEqual(denies[1][1], "eval.log")

    def test_strip_globs_match_anywhere_with_relative_patterns(self) -> None:
        pol = Policy.from_config([], ["**/secret-notes.md"], home="")
        self.assertEqual(deny_reason("/data/a/secret-notes.md", pol), "strip_glob:**/secret-notes.md")
        self.assertIsNone(deny_reason("/data/a/notes.md", pol))


class PrepareSandboxTests(unittest.TestCase):
    def test_sandbox_keeps_trajs_and_instructions_and_drops_grader_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            monet = root / "monet"
            (monet / "harness").mkdir(parents=True)
            (monet / "memory").mkdir()
            (monet / "env").mkdir()
            (monet / "harness" / "agent.py").write_text("agent")
            outside = root / "results" / "tasks" / "018__s0"
            outside.mkdir(parents=True)
            (outside / "traj.jsonl").write_text('{"step_num": 1}\n')
            (outside / "eval.log").write_text("GRADER")
            (outside / "result.json").write_text("{}")
            teacher = root / "teachers" / "043" / "trace.md"
            teacher.parent.mkdir(parents=True)
            teacher.write_text("## step 1\n")
            sandbox, prompt = prepare_sandbox(
                root / "sandbox", monet,
                failing=[("018__s0", outside / "traj.jsonl")],
                teachers=[("043", teacher)],
                instructions={"018": "Schedule the review."},
                prompt=f"work in {monet}\ntrace {outside / 'traj.jsonl'}\nteacher {teacher}\n",
                bind="memory", mirror=["harness", "env"],
            )
            self.assertEqual(sorted(path.name for path in sandbox.iterdir()),
                             ["context", "env", "harness", "memory", "prompt.md"])
            copied = sandbox / "context" / "failing" / "018__s0" / "traj.jsonl"
            self.assertEqual(copied.read_text(), '{"step_num": 1}\n')
            self.assertFalse(copied.is_symlink())
            self.assertEqual((sandbox / "context" / "instructions" / "018.txt").read_text(),
                             "Schedule the review.")
            self.assertEqual((sandbox / "harness" / "agent.py").read_text(), "agent")
            self.assertFalse(any(path.name in {"eval.log", "result.json"} for path in sandbox.rglob("*")))
            self.assertNotIn(str(monet), prompt)
            self.assertIn("context/failing/018__s0/traj.jsonl", prompt)
            self.assertNotIn("GRADER", prompt)
            self.assertEqual(bind_spec(sandbox, monet, "memory"),
                             [{"src": str(monet / "memory"), "dst": str(sandbox / "memory")}])

    def test_default_layout_is_the_skill_directory_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            monet = Path(tmp) / "monet"
            (monet / "skills").mkdir(parents=True)
            (monet / "src").mkdir()
            sandbox, _ = prepare_sandbox(Path(tmp) / "sb", monet, failing=[], teachers=[],
                                         instructions={}, prompt="hi", bind="skills")
            self.assertEqual(sorted(p.name for p in sandbox.iterdir()), ["context", "prompt.md", "skills"])

    def test_host_paths_are_stripped_from_the_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            monet = root / "monet"
            memory = monet / "memory"
            memory.mkdir(parents=True)
            (memory / "README.md").write_text(
                f"See {HOST}/evolvee/agent/memory/README.md and {HOST}/evolvee/agent-b/memory/README.md\n")
            (monet / "harness").mkdir()
            (monet / "harness" / "agent.py").write_text(
                f"path = '{HOST}/beagle/results/run/traj.jsonl'\nother = '/srv/Bench-V9-v1/x'\n")
            (monet / "env").mkdir()
            pol = Policy.from_config([], ["*/Bench-V9*"], home=HOST)
            sandbox, prompt = prepare_sandbox(
                root / "sandbox", monet, failing=[], teachers=[], instructions={},
                prompt=f"also {HOST}/evolvee/agent and /home/user/Desktop/note and {HOST}x/keep",
                bind="memory", mirror=["harness", "env"], policy=pol,
            )
            harness = (sandbox / "harness" / "agent.py").read_text()
            self.assertFalse((sandbox / "memory" / "README.md").exists())    # a bind, not a copy
            self.assertNotIn(HOST + "/", harness)
            self.assertNotIn("Bench-V9", harness)
            self.assertNotIn(HOST + "/", prompt)
            self.assertIn("/home/user/Desktop/note", prompt)
            self.assertIn(f"{HOST}x/keep", prompt)                           # not under the home
            self.assertIn(f"{HOST}/evolvee", (memory / "README.md").read_text())

    @unittest.skipUnless(os.geteuid() == 0, NOT_ROOT)
    def test_skill_written_in_the_sandbox_lands_in_the_worktree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            monet = root / "monet"
            (monet / "memory").mkdir(parents=True)
            sandbox, _prompt = prepare_sandbox(root / "sandbox", monet, failing=[], teachers=[],
                                               instructions={}, prompt="hi", bind="memory")
            script = (
                "import os, subprocess\n"
                "from pathlib import Path\n"
                "src, dst = Path(os.environ['SRC']), Path(os.environ['DST'])\n"
                "subprocess.check_call(['mount', '--bind', str(src), str(dst)])\n"
                "skill = dst / 'wps'\n"
                "skill.mkdir()\n"
                "(skill / 'SKILL.md').write_text('procedure\\n', encoding='utf-8')\n"
            )
            env = dict(os.environ, SRC=str(monet / "memory"), DST=str(sandbox / "memory"))
            proc = subprocess.run(["sudo", "-n", "-E", "unshare", "--mount", "--", sys.executable, "-c", script],
                                  env=env, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual((monet / "memory" / "wps" / "SKILL.md").read_text(encoding="utf-8"), "procedure\n")

    def test_prompt_rewrite_is_longest_first(self) -> None:
        text = rewrite_prompt("/tmp/root/monet and /tmp/root", [("/tmp/root", "."), ("/tmp/root/monet", "memory")])
        self.assertEqual(text, "memory and .")


class MountNamespaceTests(unittest.TestCase):
    @unittest.skipUnless(os.geteuid() == 0, NOT_ROOT)
    def test_hidden_tree_is_unreadable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hidden = root / "beagle"
            hidden.mkdir()
            (hidden / "eval.log").write_text("GRADER")
            sandbox = root / "sandbox"
            sandbox.mkdir()
            (sandbox / "prompt.md").write_text("visible")
            spec = {"sandbox": str(sandbox), "binds": [], "hide": [str(hidden)],
                    "uid": os.getuid(), "gid": os.getgid()}
            spec_path = root / "spec.json"
            spec_path.write_text(json.dumps(spec))
            inner = (
                "import pathlib\n"
                f"hidden=pathlib.Path({str(hidden / 'eval.log')!r})\n"
                f"visible=pathlib.Path({str(sandbox / 'prompt.md')!r})\n"
                "print('VISIBLE' if visible.read_text()=='visible' else 'NO')\n"
                "try:\n    hidden.read_text()\n    print('LEAK')\n"
                "except OSError:\n    print('HIDDEN')\n"
            )
            proc = subprocess.run(
                ["sudo", "-n", "-E", "unshare", "--mount", "--propagation", "private", "--",
                 sys.executable, str(Path(sandbox_enter.__file__)), str(spec_path), "--",
                 sys.executable, "-c", inner],
                capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("VISIBLE", proc.stdout)
            self.assertIn("HIDDEN", proc.stdout)
            self.assertNotIn("LEAK", proc.stdout)
            self.assertNotEqual(SANDBOX_SETUP_EXIT, proc.returncode)

    @unittest.skipUnless(os.geteuid() == 0, NOT_ROOT)
    def test_allow_list_shows_only_the_bound_dirs(self) -> None:
        user = str(Path.home())
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            stage = root / "stage"
            stage.mkdir()
            (stage / "prompt.md").write_text("visible")
            home = stage / "home"
            home.mkdir()
            (home / "auth.txt").write_text("token")
            agent = root / "agent"
            agent.mkdir()
            (agent / "cursor-agent").write_text("#!/bin/sh\necho agent\n")
            marker = Path("/tmp/beagle-allow-marker")
            marker.write_text("host")
            spec = {
                "sandbox": str(stage), "cover": [user, "/tmp", "/var/tmp"],
                "bind_back": [{"src": str(stage), "dst": str(stage)},
                              {"src": str(home), "dst": str(home)},
                              {"src": str(agent), "dst": f"{user}/.local/share/cursor-agent", "ro": True}],
                "symlink": {"path": f"{user}/.local/bin/cursor-agent",
                            "target": f"{user}/.local/share/cursor-agent/cursor-agent"},
                "uid": os.getuid(), "gid": os.getgid(),
            }
            spec_path = root / "spec.json"
            spec_path.write_text(json.dumps(spec))
            inner = (
                "import os, pathlib\n"
                f"stage=pathlib.Path({str(stage)!r})\n"
                f"agent=pathlib.Path({user + '/.local/share/cursor-agent/cursor-agent'!r})\n"
                "print('PROMPT', stage.joinpath('prompt.md').read_text())\n"
                "print('AGENT', agent.read_text().splitlines()[0])\n"
                "try:\n    agent.with_name('new').write_text('x')\n    print('AGENT_WRITABLE')\n"
                "except OSError:\n    print('AGENT_RO')\n"
                f"print('HOME_LIST', ','.join(sorted(os.listdir({user!r}))))\n"
                "print('TMP_LIST', ','.join(sorted(os.listdir('/tmp'))))\n"
                "print('MARKER', pathlib.Path('/tmp/beagle-allow-marker').exists())\n"
                "print('HELPER', any(i.name.startswith('beagle-sandbox-host') for i in pathlib.Path('/run').iterdir()))\n"
            )
            try:
                proc = subprocess.run(
                    ["sudo", "-n", "-E", "unshare", "--mount", "--propagation", "private", "--",
                     sys.executable, str(Path(sandbox_enter.__file__)), str(spec_path), "--",
                     sys.executable, "-c", inner],
                    capture_output=True, text=True, check=False)
            finally:
                marker.unlink(missing_ok=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            text = "\n" + proc.stdout
            for line in ("PROMPT visible", "AGENT #!/bin/sh", "AGENT_RO", "HOME_LIST .local",
                         "TMP_LIST ", "MARKER False", "HELPER False"):
                self.assertIn("\n" + line + "\n", text)


class NamespaceCheckTests(unittest.TestCase):
    COVER = (HOST, "/tmp", "/var/tmp")

    def _bound(self) -> list[str]:
        return [STAGE, f"{STAGE}/home", f"{HOST}/.local/share/cursor-agent"]

    def test_namespace_check_rejects_anything_beyond_the_bound_dirs(self) -> None:
        report, leaked = format_namespace_check("analyze", {
            "/": "bin\nhome\ntmp\nusr\nvar\nbeagle\n",
            HOST: ".local\nbeagle\n",
            "/tmp": "monet_cursor_home_x\n",
            "/var/tmp": "beagle-proposer-sandboxes\nsystemd-private-x\n",
        }, bound=self._bound(), root_allow=["bin", "home", "tmp", "usr", "var"], cover=list(self.COVER))
        self.assertTrue(leaked)
        self.assertIn("unexpected: beagle", report)
        self.assertIn("unexpected: monet_cursor_home_x", report)
        self.assertIn("unexpected: systemd-private-x", report)

    def test_namespace_check_passes_when_only_bound_dirs_show(self) -> None:
        report, leaked = format_namespace_check("implement", {
            "/": "bin\nhome\ntmp\nusr\nvar\n",
            HOST: ".local\n",
            "/tmp": "",
            "/var/tmp": "beagle-proposer-sandboxes\n",
        }, bound=self._bound(), root_allow=["bin", "home", "tmp", "usr", "var"], cover=list(self.COVER))
        self.assertFalse(leaked)
        self.assertIn(f"$ ls -A {HOST}", report)
        self.assertIn(".local", report)
        self.assertIn("(empty)", report)
        self.assertNotIn("unexpected:", report)

    def test_namespace_check_rejects_a_missing_bind(self) -> None:
        _report, leaked = format_namespace_check("analyze", {
            "/": "bin\nhome\ntmp\nvar\n", HOST: "", "/tmp": "", "/var/tmp": "",
        }, bound=self._bound(), root_allow=["bin", "home", "tmp", "var"], cover=list(self.COVER))
        self.assertTrue(leaked)

    def test_wrapper_command_is_unshare(self) -> None:
        argv = wrapper_command(Path("/tmp/spec.json"))
        self.assertEqual(argv[:7], ["sudo", "-n", "-E", "unshare", "--mount", "--propagation", "private"])
        self.assertNotIn("--net", argv)
        self.assertIn("--", argv)
        self.assertTrue(argv[-1] == "--" or argv[-2] == "--")


class CoveredTreeTests(unittest.TestCase):
    def test_tmpfs_covers_hidden_dirs_and_absolute_strip_globs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            for name in ("beagle", "teacher_index", "eval_campaigns", "bench-memory-v1",
                         "bench-memory-v1-a2", "Bench-V9-v1"):
                (home / name).mkdir()
            (home / "bench-memory-v1-notdir").write_text("x")
            pol = Policy.from_config([home / "teacher_index", home / "eval_campaigns", home / "beagle"],
                                     [f"{home}/bench-memory-*", f"{home}/Bench-V9*", "**/eval.log"],
                                     home=home)
            found = covered_trees(pol)
        for name in ("teacher_index", "eval_campaigns", "bench-memory-v1", "bench-memory-v1-a2", "Bench-V9-v1"):
            self.assertIn(str(home / name), found)
        self.assertNotIn(str(home / "bench-memory-v1-notdir"), found)

    def test_spec_binds_the_stage_home_and_agent_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            user = Path(tmp) / "user"
            agent = user / ".local" / "share" / "cursor-agent"
            (agent / "versions").mkdir(parents=True)
            (agent / "versions" / "cursor-agent").write_text("bin")
            (user / ".local" / "bin").mkdir(parents=True)
            os.symlink(agent / "versions" / "cursor-agent", user / ".local" / "bin" / "cursor-agent")
            root = Path(tmp) / "stage"
            monet = Path(tmp) / "monet"
            (monet / "memory").mkdir(parents=True)
            root.mkdir()
            pol = Policy.from_config([], [], home=user)
            spec_path = write_spec(root, monet, policy=pol, stage="analyze")
            spec = json.loads(spec_path.read_text())
        self.assertEqual(spec["cover"], [str(user), "/tmp", "/var/tmp"])
        self.assertEqual(spec["binds"], [])
        self.assertEqual(spec["hide"], hide_paths(pol))
        self.assertEqual(spec["source_home"], str(user))
        dsts = [(item["dst"], bool(item.get("ro"))) for item in spec["bind_back"]]
        self.assertEqual(dsts[0], (str(root), False))
        self.assertEqual(dsts[1], (str(root / "memory"), False))
        self.assertEqual(spec["bind_back"][1]["src"], str(monet / "memory"))
        self.assertEqual(dsts[2], (str(root / "home"), False))
        self.assertEqual(dsts[3], (str(agent), True))
        self.assertEqual(spec["symlink"]["target"], str(agent / "versions" / "cursor-agent"))
        self.assertEqual(spec["check_path"], str(root / "namespace_check.txt"))
        self.assertNotIn("--net", command_prefix(spec_path))
        self.assertIn("usr", spec["root_allow"])

    def test_stage_check_rejects_a_missing_block_and_a_leak(self) -> None:
        self.assertFalse(sandbox_stage_effective("wrapper: sudo\n", "analyze"))
        clean = f"# analyze\n$ ls -A /tmp\n(empty)\n$ ls -A {HOST}\n.local\n"
        self.assertTrue(sandbox_stage_effective(clean, "analyze"))
        self.assertFalse(sandbox_stage_effective(clean + "unexpected: beagle\n", "analyze"))


class FreshHomeTests(unittest.TestCase):
    def test_stage_home_copies_auth_and_skips_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            real = Path(tmp) / "real"
            (real / ".cursor" / "chats" / "sess").mkdir(parents=True)
            (real / ".cursor" / "cli-config.json").write_text(json.dumps({
                "version": 1, "authInfo": {"token": "stage"}, "model": "hidden"}))
            (real / ".config" / "cursor").mkdir(parents=True)
            (real / ".config" / "cursor" / "auth.json").write_text('{"accessToken":"stage"}')
            stage = Path(tmp) / "stage" / "home"
            sandbox_enter.prepare_home(stage, real)
            self.assertFalse((stage / ".cursor" / "chats").exists())
            auth = stage / ".config" / "cursor" / "auth.json"
            self.assertTrue(auth.is_file())
            self.assertFalse(auth.is_symlink())
            cfg = json.loads((stage / ".cursor" / "cli-config.json").read_text())
            self.assertNotIn("model", cfg)
            self.assertEqual(cfg["authInfo"]["token"], "stage")


class PrivilegeDropOrderTests(unittest.TestCase):
    def test_supplementary_groups_drop_before_setgid_and_setuid(self) -> None:
        from unittest.mock import patch
        calls: list[tuple[str, object]] = []
        with tempfile.TemporaryDirectory() as tmp:
            spec = {"sandbox": tmp, "uid": 4242, "gid": 4343}
            cwd = os.getcwd()
            try:
                with patch.object(sandbox_enter.os, "getuid", return_value=0), \
                     patch.object(sandbox_enter.os, "setgroups", side_effect=lambda g: calls.append(("setgroups", list(g)))), \
                     patch.object(sandbox_enter.os, "setgid", side_effect=lambda g: calls.append(("setgid", g))), \
                     patch.object(sandbox_enter.os, "setuid", side_effect=lambda u: calls.append(("setuid", u))):
                    sandbox_enter.apply_spec(spec)
            finally:
                os.chdir(cwd)
        self.assertEqual(calls, [("setgroups", []), ("setgid", 4343), ("setuid", 4242)])

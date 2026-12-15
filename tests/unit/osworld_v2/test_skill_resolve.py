"""Skill directory resolution for the runner and the pipeline."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from beagle.benchmarks.osworld_v2.skill_resolve import resolve


def _store(names: list[str]) -> str:
    root = tempfile.mkdtemp()
    for name in names:
        folder = Path(root) / name
        folder.mkdir()
        (folder / "SKILL.md").write_text(f"# {name}\n", encoding="utf-8")
    return root


class ResolveTests(unittest.TestCase):
    def test_084_vscode_reaper_includes_both_spellings_and_multi_apps(self) -> None:
        memory = _store(["vscode", "vs_code", "reaper", "multi_apps"])
        found = resolve(["vscode", "reaper"], memory)
        self.assertCountEqual(found, ["vscode", "vs_code", "reaper", "multi_apps"])
        self.assertEqual(found[-1], "multi_apps")

    def test_072_chrome_does_not_add_multi_apps(self) -> None:
        memory = _store(["chrome", "multi_apps", "vs_code"])
        self.assertEqual(resolve(["chrome"], memory), ["chrome"])

    def test_018_mailhub_calendar_adds_multi_apps(self) -> None:
        memory = _store(["mailhub", "calendar", "multi_apps", "chrome"])
        self.assertEqual(
            resolve(["mailhub", "calendar"], memory),
            ["mailhub", "calendar", "multi_apps"],
        )

    def test_no_related_apps_is_empty_even_when_multi_apps_exists(self) -> None:
        memory = _store(["chrome", "multi_apps"])
        self.assertEqual(resolve(None, memory), [])
        self.assertEqual(resolve([], memory), [])
        self.assertEqual(resolve("", memory), [])

    def test_chrome_aliases_and_missing_dir_are_not_invented(self) -> None:
        memory = _store(["chrome"])
        self.assertEqual(resolve(["google-chrome"], memory), ["chrome"])
        self.assertEqual(resolve(["browser"], memory), ["chrome"])
        self.assertEqual(resolve(["reaper"], memory), [])

    def test_directory_without_skill_file_is_ignored(self) -> None:
        memory = _store(["chrome"])
        (Path(memory) / "reaper").mkdir()
        self.assertEqual(resolve(["reaper"], memory), [])


class SkillInjectFileTests(unittest.TestCase):
    def test_empty_injection_still_writes_hashes(self) -> None:
        from beagle.benchmarks.osworld_v2.skill_resolve import skill_injection, write_skill_inject

        memory = _store(["chrome"])
        record = skill_injection(["reaper"], memory)
        self.assertEqual(record["related_apps"], [])
        self.assertEqual(record["task_apps"], ["reaper"])
        self.assertEqual(record["injected"], [])
        self.assertEqual(record["sha256"], {})
        self.assertEqual(record["skills"], "")
        with tempfile.TemporaryDirectory() as episode:
            write_skill_inject(episode, record)
            payload = json.loads((Path(episode) / "skill_inject.json").read_text())
        self.assertEqual(payload["related_apps"], [])
        self.assertEqual(payload["injected"], [])
        self.assertEqual(payload["sha256"], {})

    def test_resolved_dirs_carry_the_file_hash(self) -> None:
        from beagle.benchmarks.osworld_v2.skill_resolve import skill_injection

        memory = _store(["vscode", "vs_code", "reaper", "multi_apps"])
        record = skill_injection(["vscode", "reaper"], memory)
        self.assertCountEqual(
            record["related_apps"], ["vscode", "vs_code", "reaper", "multi_apps"]
        )
        self.assertEqual(record["task_apps"], ["vscode", "reaper"])
        self.assertCountEqual(record["injected"], record["related_apps"])
        for name in record["injected"]:
            raw = (Path(memory) / name / "SKILL.md").read_bytes()
            self.assertEqual(record["sha256"][name], hashlib.sha256(raw).hexdigest())
            self.assertIn(f"# {name}", record["skills"])


if __name__ == "__main__":
    unittest.main()

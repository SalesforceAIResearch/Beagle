"""Evaluate slots share the machine up to options.vm_cap guests (default 16)."""

from __future__ import annotations

from beagle.benchmarks.osworld_v2.eval_lock import (
    blocks,
    campaign_facts,
    env_sum,
    over_cap,
    refusal,
)


def test_two_evaluates_with_different_dirs_may_run() -> None:
    assert blocks(
        "evaluate",
        "/home/user/beagle/results/eval-a",
        "evaluate",
        "/home/user/beagle/results/eval-b",
    ) is False


def test_same_run_dir_blocks() -> None:
    assert blocks(
        "evaluate",
        "/home/user/beagle/results/eval-a",
        "evaluate",
        "/home/user/beagle/results/eval-a",
    ) is True


def test_evolve_beside_another_evolve_when_independent() -> None:
    assert blocks(
        "evolve",
        "/home/user/beagle/results/evolve-a",
        "evolve",
        "/home/user/beagle/results/evolve-b",
        our_db="/home/user/beagle/results/evolve-a/self_evolve/evolve-a/state.db",
        other_db="/home/user/beagle/results/evolve-b/self_evolve/evolve-b/state.db",
        our_claimed=("046", "080", "084", "089"),
        other_claimed=("008", "013", "016"),
    ) is False


def test_evolve_refuses_without_state_facts() -> None:
    assert blocks(
        "evolve",
        "/home/user/beagle/results/evolve-d",
        "evolve",
        "/home/user/beagle/results/evolve-a",
    ) is True
    assert refusal(
        "evolve",
        "/home/user/beagle/results/evolve-d",
        "evolve",
        "/home/user/beagle/results/evolve-a",
    ) == "state.db path unknown"


def test_evolve_refuses_a_shared_state_db() -> None:
    shared = "/home/user/beagle/results/shared/self_evolve/darwinx/state.db"
    reason = refusal(
        "evolve",
        "/home/user/beagle/results/one",
        "evolve",
        "/home/user/beagle/results/two",
        our_db=shared,
        other_db=shared,
        our_claimed=("046",),
        other_claimed=("008",),
    )
    assert reason is not None
    assert reason.startswith("same state.db")


def test_evolve_refuses_overlapping_claimed_tasks() -> None:
    reason = refusal(
        "evolve",
        "/home/user/beagle/results/one",
        "evolve",
        "/home/user/beagle/results/two",
        our_db="/home/user/beagle/results/one/self_evolve/one/state.db",
        other_db="/home/user/beagle/results/two/self_evolve/two/state.db",
        our_claimed=("046", "084"),
        other_claimed=("084", "080"),
    )
    assert reason == "claimed tasks overlap: 084"


def test_evolve_refuses_when_claimed_tasks_are_missing() -> None:
    reason = refusal(
        "evolve",
        "/home/user/beagle/results/one",
        "evolve",
        "/home/user/beagle/results/two",
        our_db="/home/user/beagle/results/one/self_evolve/one/state.db",
        other_db="/home/user/beagle/results/two/self_evolve/two/state.db",
        our_claimed=None,
        other_claimed=("008",),
    )
    assert reason == "claimed tasks missing"


def test_campaign_facts_follow_the_run_name() -> None:
    run_dir, db, claimed, repo = campaign_facts({
        "run": {
            "dir": "/home/user/beagle/results",
            "name": "evolve-b",
        },
        "data": [{"options": {"priority_tasks": ["008", "013", "016"]}}],
    })
    assert run_dir == "/home/user/beagle/results/evolve-b"
    assert db == (
        "/home/user/beagle/results/evolve-b/self_evolve/"
        "evolve-b/state.db"
    )
    assert claimed == ("008", "013", "016")
    assert repo == ""


def test_claimed_overlap_is_allowed_across_evolvee_repos() -> None:
    kwargs = dict(
        our_db="/home/user/beagle/results/one/self_evolve/one/state.db",
        other_db="/home/user/beagle/results/two/self_evolve/two/state.db",
        our_claimed=("084", "072"),
        other_claimed=("084", "046"),
    )
    same = refusal(
        "evolve",
        "/home/user/beagle/results/one",
        "evolve",
        "/home/user/beagle/results/two",
        our_repo="/home/user/evolvee/opengcua.git",
        other_repo="/home/user/evolvee/opengcua.git",
        **kwargs,
    )
    assert same == "claimed tasks overlap: 084"
    different = refusal(
        "evolve",
        "/home/user/beagle/results/evolve-e",
        "evolve",
        "/home/user/beagle/results/evolve-a",
        our_repo="/home/user/evolvee/vanilla.git",
        other_repo="/home/user/evolvee/opengcua.git",
        **kwargs,
    )
    assert different is None


def test_evolve_may_start_beside_an_evaluate() -> None:
    assert blocks(
        "evolve",
        "/home/user/beagle/results/evolve-c",
        "evaluate",
        "/home/user/beagle/results/eval-c",
    ) is False


def test_evolve_refuses_an_evaluate_in_the_same_run_dir() -> None:
    assert blocks(
        "evolve",
        "/home/user/beagle/results/eval-c",
        "evaluate",
        "/home/user/beagle/results/eval-c",
    ) is True


def test_evaluate_may_start_beside_an_evolve() -> None:
    assert blocks(
        "evaluate",
        "/home/user/beagle/results/eval-a",
        "evolve",
        "/home/user/beagle/results/evolve-d",
    ) is False


def test_env_cap_includes_this_launch(monkeypatch) -> None:
    from beagle.benchmarks.osworld_v2.eval_lock import vm_cap

    assert vm_cap() == 16
    assert env_sum(4, [4, 4]) == 12
    assert over_cap(4, [4, 4]) is False
    # R41: the sum cap leaves room for the kept instance (16 guests - 1 = 15).
    assert over_cap(4, [4, 4, 3]) is False
    assert over_cap(4, [4, 4, 4]) is True
    # Merged code: the cap is the benchmark option vm_cap (osworld-v2: RELAY_VM_CAP).
    from beagle.benchmarks.osworld_v2.eval_lock import config_env_cap
    assert vm_cap(8) == 8 and vm_cap("8") == 8
    assert over_cap(4, [5], config_env_cap(8)) is True
    assert vm_cap("nonsense") == 16 and vm_cap(0) == 16


def test_unknown_evaluate_dir_blocks() -> None:
    assert blocks("evaluate", "/tmp/a", "evaluate", None) is True
    assert blocks("evaluate", "/tmp/a", "worker", "/tmp/b") is True


def test_argv_num_envs_reads_the_flag() -> None:
    from beagle.benchmarks.osworld_v2.eval_lock import argv_num_envs

    args = ["run_multienv_claude.py", "--num_envs", "4", "--max_steps", "1"]
    assert argv_num_envs(args) == 4
    assert argv_num_envs(["run_multienv_claude.py", "--num_envs=4"]) == 4
    assert argv_num_envs(["run_multienv_claude.py", "--model", "x"]) is None


def test_held_count_matches_a_pid_in_the_held_section() -> None:
    from beagle.benchmarks.osworld_v2.eval_lock import held_count

    text = """
## Held
held: 8
- run A: 4, pid 2100001, model claude-opus-5-5
- run B: 4, pid 2100011, script pid 2100012, model claude-opus-4-8

## Attempt 1
- run B pid 2100003 stopped, 0 episodes measured
"""
    assert held_count(text, {2100002, 2100001}) == 4
    assert held_count(text, {2100012}) == 4
    assert held_count(text, {2100003}) is None


def test_a_shell_with_the_words_is_not_a_runner() -> None:
    from beagle.benchmarks.osworld_v2.eval_lock import is_runner_argv

    shell = ["/bin/bash", "-c", "grep -F 'beagle evaluate' && echo run_multienv_claude.py"]
    launcher = ["bash", "scripts/launch_evolve.sh", "cfg.yaml", "--evaluate"]
    assert is_runner_argv(shell) is False
    assert is_runner_argv(launcher) is False
    assert is_runner_argv([
        "/home/user/beagle/.venv/bin/python3",
        "/home/user/beagle/.venv/bin/beagle",
        "evaluate",
        "--config",
        "x",
    ]) is True
    assert is_runner_argv([
        "/home/user/beagle/.venv/bin/python3",
        "/home/user/beagle/.venv/bin/beagle",
        "evolve",
        "--config",
        "x",
    ]) is True
    assert is_runner_argv([
        "/home/user/OSWorld-V2/.venv/bin/python",
        "scripts/python/run_multienv_claude.py",
        "--num_envs",
        "4",
    ]) is True

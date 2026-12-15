"""A screenshot PIL cannot decode is infrastructure, not an agent crash.

The messages are the ones PIL 11 in the OSWorld venv raises for a PNG with a
corrupt IDAT, a truncated JPEG, and bytes that are not an image.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from beagle.benchmarks.osworld_v2.episode_infra import (
    classify_episode_infra,
    read_infra_error,
    write_infra_marker,
)


class UnidentifiedImageError(OSError):
    """Same name and base as PIL.UnidentifiedImageError."""


DECODE_ERRORS = [
    OSError("broken data stream when reading image file"),
    OSError("image file is truncated (114 bytes not processed)"),
    OSError("image file is truncated"),
    UnidentifiedImageError("cannot identify image file <_io.BytesIO object at 0x7e8675f69b70>"),
]


@pytest.mark.parametrize("error", DECODE_ERRORS, ids=lambda e: str(e)[:30])
def test_image_decode_errors_are_infra(error: OSError) -> None:
    trace = (
        'File "lib_run_single.py", line 412, in run_single_example\n'
        "    obs = env.step(action)\n"
        'File "PIL/ImageFile.py", line 319, in load\n'
    )
    assert classify_episode_infra(error, trace) == "screenshot-decode"


def test_decode_error_leaves_an_unmeasured_marker(tmp_path: Path) -> None:
    error = DECODE_ERRORS[0]
    kind = classify_episode_infra(error, "")
    write_infra_marker(str(tmp_path), kind, error)
    assert not (tmp_path / "result.txt").exists()
    assert read_infra_error(tmp_path) == (
        "INFRA: screenshot-decode: OSError: broken data stream when reading image file"
    )


@pytest.mark.parametrize("error", [
    OSError("[Errno 2] No such file or directory: 'out.png'"),
    OSError("[Errno 28] No space left on device"),
    ValueError("image size is zero"),
])
def test_other_errors_stay_agent_crashes(error: Exception) -> None:
    assert classify_episode_infra(error, "") is None


def test_decode_text_only_in_the_traceback_is_not_infra() -> None:
    # A chained error: the decode failure was handled, and a different error ended the episode.
    trace = (
        "OSError: broken data stream when reading image file\n\n"
        "During handling of the above exception, another exception occurred:\n\n"
        "KeyError: 'action'\n"
    )
    assert classify_episode_infra(KeyError("action"), trace) is None

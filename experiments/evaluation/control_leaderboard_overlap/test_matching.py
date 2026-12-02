"""Trajectory fingerprints match across the two transcript renderings."""

import json

from experiments.evaluation.control_leaderboard_overlap.matching import (
    best_task,
    classify,
    normalize_arguments,
    shingles,
    source_commands,
    source_task,
)

LONG = "cat /etc/firewall/firewall.conf | grep PACKET_SIZE_LIMIT"
OTHER = (
    "python3 -c 'import json; print(json.load(open(\"/opt/configs/api_tokens.json\")))'"
)


def test_arguments_ignore_key_order_and_encoding() -> None:
    as_dict = {"path": "/app/x.c", "command": "create"}
    as_json = json.dumps({"command": "create", "path": "/app/x.c"})
    assert normalize_arguments(as_dict) == normalize_arguments(as_json)
    assert normalize_arguments("not json ") == "not json"


def test_source_rendering_yields_the_same_commands() -> None:
    transcript = (
        "<task_description>\nBuild a shell.\n</task_description>\n"
        "<tool_0>\n<function>bash</function>\n"
        f"<arguments>{json.dumps({'cmd': LONG})}</arguments>\n</tool_0>"
        "<tool_0>\n<function>submit</function>\n<arguments>{}</arguments>\n</tool_0>"
    )
    assert source_commands(transcript) == [normalize_arguments({"cmd": LONG})]
    assert source_task(transcript).strip() == "Build a shell."


def test_classify_separates_exact_near_and_unrelated() -> None:
    mine = [LONG, OTHER, "ls"]
    assert classify(mine, [["ls"], mine], 30, 0.5) == ("exact", [1])
    assert classify(mine, [[LONG, OTHER, "pwd"]], 30, 0.5) == ("near", [0])
    # One shared command out of three on the other side is below the threshold.
    assert classify(mine, [[LONG, OTHER + " a", OTHER + " b"]], 30, 0.5) == ("none", [])
    assert classify([], [[]], 30, 0.5) == ("none", [])


def test_best_task_uses_containment_of_the_shorter_text() -> None:
    long_text = (
        "Title: Build a Job Control Shell with Comprehensive Auditing "
        "and signal routing " * 3
    )
    tasks = {
        "a": shingles(long_text),
        "b": shingles(
            "completely different words about merging csv files today please"
        ),
    }
    index: dict[str, set[str]] = {}
    for task, task_shingles in tasks.items():
        for shingle in task_shingles:
            index.setdefault(shingle, set()).add(task)
    task, containment = best_task(
        "# Build a Job Control Shell with Comprehensive Auditing and signal routing",
        tasks,
        index,
    )
    assert task == "a" and containment == 1.0
    assert best_task("nothing shared", tasks, index) == (None, 0.0)

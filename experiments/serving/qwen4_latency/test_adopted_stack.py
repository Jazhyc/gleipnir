"""The adopted stack's record names what `pod_200k.sh` measured."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

from experiments.serving.qwen4_latency.patches import PATCHES

HERE = Path(__file__).parent
STACK = json.loads((HERE / "adopted_stack.json").read_text())


def test_patches_are_the_measured_ones() -> None:
    """The patch list the `caching_*` runs applied, expanded by bash."""
    script = (HERE / "pod_200k.sh").read_text()
    names = "KEEP|FOLD|NEW|DEFER|QSA|META|PATHWAY|PATHWAY2"
    lines = re.findall(rf"^(?:{names})=.*$", script, re.M)
    applied = re.search(r'regular r4_\$step "(.*?gdn_cp_from_2048)"', script)
    assert applied is not None
    command = "\n".join([*lines, f'echo "{applied[1]}"'])
    out = subprocess.run(
        ["bash", "-c", command], capture_output=True, text=True, check=True, env={}
    )
    assert out.stdout.split() == list(STACK["patches"])
    assert set(STACK["patches"]) <= set(PATCHES)


def test_graph_sizes_are_the_measured_ones() -> None:
    name = STACK["server_args"]["--compilation-config"].removeprefix("@")
    digest = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
    assert digest == STACK["sha256"][name]

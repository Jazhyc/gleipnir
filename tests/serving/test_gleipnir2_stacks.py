"""The version 2 image's stacks and patched vLLM packages, without vLLM."""

import hashlib
import json
from pathlib import Path

import pytest

from experiments.evaluation.qwen4_ood import canonical_topk
from experiments.release_serving.gleipnir2 import stacks, vllm_trees
from experiments.release_serving.gleipnir2.stacks import BLACKWELL, HOPPER, STACKS
from experiments.serving.qwen4_latency.patches import PATCHES

ADOPTED = json.loads((stacks.LATENCY / "adopted_stack.json").read_text())


def test_blackwell_is_the_adopted_stack():
    replaced = {"hash_packed_tokens", "pack_ids_once_check", "pack_ids_once_send"}
    names = [p for p in ADOPTED["patches"] if p not in replaced]
    names[names.index("lazy_conv_tables")] = "lazy_conv_tables_0_36"
    assert list(BLACKWELL.patches) == names
    args = dict(zip(BLACKWELL.args[::2], BLACKWELL.args[1::2], strict=True))
    assert args.items() <= ADOPTED["server_args"].items()
    adopted = ADOPTED["environment"]
    ours = dict(BLACKWELL.environment)
    assert float(ours.pop("GLEIPNIR_SCHEDULER_SPEED")) > 0  # adopted without an order
    for name, value in ours.items():
        if value.endswith(".json"):
            digest = hashlib.sha256(Path(value).read_bytes()).hexdigest()
            assert digest == ADOPTED["sha256"][adopted[name].rpartition("/")[2]]
        else:
            assert adopted[name] == value


def test_native_kernels_are_the_adopted_ones():
    lines = (stacks.HERE / "native.sha256").read_text().splitlines()
    digests = {name: digest for digest, name in map(str.split, lines)}
    recorded = ADOPTED["sha256"]["csrc/libgleipnir_qwen4.so"]
    assert digests["libgleipnir_qwen4.so"] == recorded


def test_a_stack_changes_each_file_once():
    for stack in STACKS:
        files = [PATCHES[name]["file"] for name in stack.patches]
        assert len({*files, vllm_trees.TOPK_FILE}) == len(files) + 1


def test_tree_links_all_but_the_changed_files(tmp_path):
    stock = tmp_path / "site/vllm"
    for name in ("__init__.py", "a.py", "deep/x/one.py", "deep/two.py", "other/b.py"):
        (stock / name).parent.mkdir(parents=True, exist_ok=True)
        (stock / name).write_text("old")
    (stock / "deep/__pycache__").mkdir()
    tree = tmp_path / "out/vllm"
    vllm_trees.link_tree(stock, tree, {"a.py": "new", "deep/x/one.py": "new"})
    changed = {"a.py", "deep/x/one.py"}
    for path in stock.rglob("*.py"):
        name = str(path.relative_to(stock))
        assert (tree / name).read_text() == ("new" if name in changed else "old")
        assert path.read_text() == "old"
    assert (tree / "other").is_symlink() and not (tree / "deep").is_symlink()
    assert not (tree / "deep/__pycache__").exists()
    with pytest.raises(ValueError, match="gone"):
        vllm_trees.link_tree(stock, tmp_path / "bad", {"gone/c.py": "new"})


def test_only_audited_files_are_patched(tmp_path, monkeypatch):
    topk = tmp_path / vllm_trees.TOPK_FILE
    topk.parent.mkdir(parents=True)
    topk.write_text(canonical_topk.ANCHOR)
    with pytest.raises(ValueError, match="audited"):
        vllm_trees.patched_files(tmp_path, HOPPER)
    digest = hashlib.sha256(topk.read_bytes()).hexdigest()
    monkeypatch.setattr(canonical_topk, "STOCK_SHA256", digest)
    layernorm = tmp_path / PATCHES[HOPPER.patches[0]]["file"]
    layernorm.parent.mkdir(parents=True)
    layernorm.write_text("changed")
    with pytest.raises(ValueError, match="gated_norm.*audited"):
        vllm_trees.patched_files(tmp_path, HOPPER)

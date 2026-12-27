"""Two-process layer split of the gated update against one process (Gloo)."""

import json

import pytest
import torch
import torch.multiprocessing as mp

from tests.helpers import token_gate as tiny

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

SPLIT = 5


def _run(
    link, *, gated, dtype, in_flight, output, tokens=None, match=0.0, frozen=False
):
    """Two updates of a tiny model; ``link`` is None for the whole model."""
    from gleipnir.training.backends.qwen4_token_gate import GatedStage, split_model
    from gleipnir.training.gated_pipeline import (
        GatedPipeline,
        GateTraining,
        optimizer_groups,
        save_adapter,
    )
    from gleipnir.training.token_gate import KeepPolicy

    model = tiny.adapted_model()
    for parameter in model.parameters():
        if not parameter.requires_grad:
            parameter.data = parameter.data.to(dtype)
    gate = tiny.token_gate(model) if gated else None
    if frozen:  # chooses blocks, adds nothing to attention
        gate.requires_grad_(False)
        gate.scorer.strength.zero_()
    layers = range(8)
    if link is not None:
        layers = range(SPLIT) if link.rank == 0 else range(SPLIT, 8)
        split_model(model, layers)
        if gate is not None:
            gate.keep_layers(layers)
    stage = GatedStage(model, gate, layers)
    pipeline = GatedPipeline(
        stage,
        tiny.loss,
        GateTraining(
            max_packed_tokens=95,
            low_rate=0.2,
            high_rate=0.6,
            min_tokens=0,
            segment_tokens=16,
            max_grad_norm=0.05,
            max_in_flight=in_flight,
            max_in_flight_tokens=tokens,
            match_weight=match,
        ),
        gated=gated,
        link=link,
        stream_dtype=dtype,
        autocast=torch.bfloat16 if dtype == torch.bfloat16 else None,
    )
    optimizer = torch.optim.AdamW(
        optimizer_groups(stage, lr=1e-3, gate_lr=1e-3, weight_decay=0.1)
    )
    metrics, gradients = [], {}
    for update in range(2):
        metrics.append(pipeline.update(tiny.features(), update, optimizer))
        if update == (1 if match else 0):  # the first only measures the states
            gradients = {n: p.grad.clone() for n, p in stage.parameters()}
    save_adapter(stage, link, output)
    policies = [None]
    if gated:
        policies += [KeepPolicy(rate=0.3), KeepPolicy(threshold=0.0, max_rate=0.7)]
        policies += [KeepPolicy(rate=0.3, order="random")]
    return metrics, gradients, pipeline.score(tiny.features(), policies)


CASES = {
    "gated": {"gated": True, "dtype": torch.float32, "in_flight": 2},
    "gated-four": {"gated": True, "dtype": torch.float32, "in_flight": 4},
    "gated-one": {"gated": True, "dtype": torch.float32, "in_flight": 1},
    "ungated": {"gated": False, "dtype": torch.float32, "in_flight": 2, "tokens": 90},
    "gated-match": {
        "gated": True,
        "dtype": torch.float32,
        "in_flight": 2,
        "match": 0.5,
    },
    "gated-frozen": {
        "gated": True,
        "dtype": torch.float32,
        "in_flight": 2,
        "frozen": True,
    },
    "gated-bf16": {"gated": True, "dtype": torch.bfloat16, "in_flight": 2},
}


def _reads(link):
    """Pruning by reads with a fresh gate, split or whole."""
    from gleipnir.training.backends.qwen4_token_gate import GatedStage, split_model
    from gleipnir.training.block_reads import collect, score_by_reads
    from gleipnir.training.gated_pipeline import GatedPipeline, GateTraining

    model = tiny.adapted_model()
    gate = tiny.token_gate(model, random=False)
    layers = range(8)
    if link is not None:
        # The model's only gated attention layer is on the second stage.
        layers = range(SPLIT) if link.rank == 0 else range(SPLIT, 8)
        split_model(model, layers)
        gate.keep_layers(layers)
    pipeline = GatedPipeline(
        GatedStage(model, gate, layers),
        tiny.loss,
        GateTraining(max_packed_tokens=95, min_tokens=0, segment_tokens=16),
        gated=True,
        link=link,
        stream_dtype=torch.float32,
    )
    examples = collect(pipeline, tiny.features())
    reads = examples and [(e.hidden, e.reads) for e in examples]
    return score_by_reads(pipeline, tiny.features(), tiny.READ_ARMS), reads


def worker(rank, root):
    from datetime import timedelta
    from pathlib import Path

    from gleipnir.training.gated_pipeline import StageLink

    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{root}/rendezvous",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        link = StageLink()
        with tiny.runtime():
            for name, options in CASES.items():
                result = _run(link, output=Path(root) / name, **options)
                torch.save(result, Path(root) / f"{name}-{rank}.pt")
            torch.save(_reads(link), Path(root) / f"reads-{rank}.pt")
    finally:
        torch.distributed.destroy_process_group()


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Every case split over two processes, and whole in this one meanwhile."""
    root = tmp_path_factory.mktemp("gated-pipeline")
    split = mp.spawn(worker, args=(str(root),), nprocs=2, join=False)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with tiny.runtime():
            whole = {
                name: _run(None, output=root / f"{name}-whole", **options)
                for name, options in CASES.items()
            }
            whole["reads"] = _reads(None)
    finally:
        torch.set_num_threads(threads)
        while not split.join():
            pass
    return root, whole


@pytest.mark.integration
@pytest.mark.parametrize("name", CASES)
def test_split_update_matches_one_process(runs, name):
    from safetensors.torch import load_file

    root, whole = runs
    metrics, gradients, scores = whole[name]
    options = CASES[name]
    assert metrics[0]["packs"] == 3
    parts = [torch.load(root / f"{name}-{r}.pt") for r in range(2)]
    assert parts[0][0] == parts[1][0], "both stages report the same metrics"
    for got, want in zip(parts[0][0], metrics, strict=True):
        assert got == pytest.approx(want, rel=1e-4)
    assert parts[0][2] is None, "only the last stage reads logits"
    for got, want in zip(parts[1][2], scores, strict=True):
        for a, b in zip(got, want, strict=True):
            assert a["kept_tokens"] == b["kept_tokens"]
            torch.testing.assert_close(a["logits"], b["logits"], atol=1e-5, rtol=1e-4)
    if "match" in options:
        assert metrics[0]["loss_match"] == 0 < metrics[1]["loss_match"]
        assert min(metrics[1]["pull_task"], metrics[1]["pull_match"]) > 0
    split = parts[0][1] | parts[1][1]
    assert split.keys() == gradients.keys()
    assert not parts[0][1].keys() & parts[1][1].keys()
    for key, want in gradients.items():
        torch.testing.assert_close(split[key], want, atol=1e-7, rtol=1e-4, msg=key)
    files = ["adapter_model.safetensors"]
    if options["gated"]:
        files.append("token_gate.safetensors")
    for file in files:
        got, want = (
            load_file(root / name / file),
            load_file(root / f"{name}-whole" / file),
        )
        assert got.keys() == want.keys()
        for key in want:
            torch.testing.assert_close(got[key], want[key], atol=1e-6, rtol=1e-4)
    configs = []
    for folder in (name, f"{name}-whole"):
        config = json.loads((root / folder / "adapter_config.json").read_text())
        config["target_modules"].sort()  # PEFT writes a set, in any order
        configs.append(config)
    assert configs[0] == configs[1]


@pytest.mark.integration
def test_a_frozen_gate_trains_only_the_adapter_and_is_saved_as_it_was(runs):
    from safetensors.torch import load_file

    root, whole = runs
    metrics, gradients, _ = whole["gated-frozen"]
    assert gradients.keys() == whole["ungated"][1].keys()
    # At full context it is the ungated model.
    want = whole["ungated"][0][0]["loss"]
    assert metrics[0]["loss_full"] == pytest.approx(want, rel=1e-5)
    assert metrics[0]["loss_pruned"] != metrics[0]["loss_full"]
    assert metrics[0]["kept_tokens"] < metrics[0]["tokens"]
    start = tiny.token_gate(tiny.adapted_model()).state_dict()
    saved = load_file(root / "gated-frozen" / "token_gate.safetensors")
    assert saved.keys() == start.keys()
    assert saved.pop("scorer.strength") == 0 and start.pop("scorer.strength") == 1
    moved = [k for k in saved if not torch.equal(saved[k], start[k])]
    assert not moved


@pytest.mark.integration
def test_split_pruning_by_reads_matches_one_process(runs):
    root, whole = runs
    nothing, reads = torch.load(root / "reads-0.pt")
    split, no_reads = torch.load(root / "reads-1.pt")
    assert nothing is None and no_reads is None
    scored, expected = whole["reads"]
    for got, want in zip(reads, expected, strict=True):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
    assert split.keys() == scored.keys()
    for name, want in scored.items():
        for a, b in zip(split[name], want, strict=True):
            assert a["kept_tokens"] == b["kept_tokens"]
            torch.testing.assert_close(a["logits"], b["logits"], atol=1e-5, rtol=1e-4)

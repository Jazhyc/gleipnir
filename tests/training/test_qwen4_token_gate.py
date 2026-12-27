"""The gated Qwen 4 forward and its single-process update (CPU, tiny model)."""

import pytest
import torch

from tests.helpers import token_gate as tiny

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

from gleipnir.training.backends import qwen4_token_gate as gated  # noqa: E402
from gleipnir.training.gated_pipeline import (  # noqa: E402
    GatedPipeline,
    GateTraining,
    optimizer_groups,
    save_adapter,
)
from gleipnir.training.token_gate import GatedLayout, KeepPolicy  # noqa: E402

KEEP_ALL = [KeepPolicy(rate=1.0)] * 4
KEEP_SOME = [KeepPolicy(rate=0.4)] * 4


def _layout():
    return GatedLayout(tiny.LENGTHS, tiny.SPANS, segment_tokens=16)


def _ids():
    rows = tiny.features()
    return torch.tensor([[t for f in rows for t in f["direct_input_ids"]]])


def _settings(**changes):
    options = {
        "max_packed_tokens": 130,
        "low_rate": 0.2,
        "high_rate": 0.6,
        "min_tokens": 0,
        "segment_tokens": 16,
    }
    return GateTraining(**{**options, **changes})


def _pipeline(stage, **changes):
    return GatedPipeline(
        stage,
        tiny.loss,
        _settings(**changes),
        gated=stage.gate is not None,
        stream_dtype=torch.float32,
    )


def test_zero_gate_without_pruning_is_the_ungated_model():
    from gleipnir.training.packing import forward_packed_monitoring_logits

    model = tiny.adapted_model()
    stage = gated.GatedStage(model, tiny.token_gate(model, random=False))
    with torch.no_grad(), tiny.runtime() as stats:
        want, _ = forward_packed_monitoring_logits(model, _ids(), tiny.LENGTHS)
        assert stats["gated_calls"] == 0
        full, kept = gated.gated_logits(stage, _ids(), _layout(), [None, KEEP_ALL])
        assert stats["gated_calls"] == 2  # layer 7, in each branch
        pruned = gated.gated_logits(stage, _ids(), _layout(), [KEEP_SOME])[0]
    torch.testing.assert_close(full, want, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(kept, want, atol=1e-6, rtol=1e-5)
    # Row 1 has nothing to prune; the others change.
    torch.testing.assert_close(pruned[1], want[1], atol=1e-6, rtol=1e-5)
    assert (pruned - want)[[0, 2, 3]].abs().amax(1).min() > 1e-4


def test_packed_rows_prune_as_they_would_alone():
    model = tiny.adapted_model()
    stage = gated.GatedStage(model, tiny.token_gate(model))
    threshold = [KeepPolicy(threshold=0.0, max_rate=0.7)]
    with tiny.runtime():
        packed = gated.gated_logits(
            stage, _ids(), _layout(), [KEEP_SOME, threshold * 4]
        )
        start = 0
        for row, (length, span) in enumerate(
            zip(tiny.LENGTHS, tiny.SPANS, strict=True)
        ):
            alone = gated.gated_logits(
                stage,
                _ids()[:, start : start + length],
                GatedLayout((length,), (span,), segment_tokens=16),
                [KEEP_SOME[:1], threshold],
            )
            for a, b in zip(alone, packed, strict=True):
                torch.testing.assert_close(a[0], b[row], atol=1e-6, rtol=1e-5)
            start += length


def test_growing_a_trajectory_leaves_finished_segments_alone():
    model = tiny.adapted_model()
    stage = gated.GatedStage(model, tiny.token_gate(model))
    ids = _ids()[:, -90:]
    tail = ids[:, -8:]
    seen = []
    with torch.no_grad(), tiny.runtime():
        for end in (42, 82):
            row = torch.cat((ids[:, :end], tail), dim=1)
            layout = GatedLayout((end + 8,), ((10, end),), segment_tokens=16)
            scores = stage.prefix(row, layout).leaves[-1]
            seen.append((scores, layout.select_blocks(scores, KEEP_SOME[:1])))
    (short, short_keep), (long, long_keep) = seen
    assert short.abs().max() > 0.1 and len(short) == 7
    torch.testing.assert_close(short, long[:7], atol=1e-6, rtol=1e-5)
    assert torch.equal(short_keep[:4], long_keep[:4])


def _reference_gradients(stage, settings):
    """The same update as one joint graph, without the detached boundary."""
    pipeline = _pipeline(stage)
    total = 0.0
    for pack in pipeline._packs(tiny.features(), update=5):
        ids = torch.tensor([[t for f in pack.rows for t in f["direct_input_ids"]]])
        boundary = stage.prefix(ids, pack.layout)
        boundary.leaves = boundary.tensors
        for branch in (
            gated.full_branch(pack.layout),
            gated.pruned_branch(pack.layout, boundary.tensors[-1], pack.policies),
        ):
            hidden, _ = stage.start(boundary, pack.layout, branch)
            logits = stage.readout(hidden, branch)
            total = total + tiny.loss(logits, pack.rows) * len(pack.rows) / 4 / 2
    total.backward()
    return float(total.detach())


@pytest.mark.parametrize("checkpoint", [False, True])
def test_update_gradients_match_one_joint_graph(checkpoint):
    model = tiny.adapted_model()
    if checkpoint:
        model.train()
        model.base_model.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    stage = gated.GatedStage(model, tiny.token_gate(model))
    with tiny.runtime():
        want_loss = _reference_gradients(stage, _settings())
        want = {n: p.grad.clone() for n, p in stage.parameters()}
        model.zero_grad()
        stage.gate.zero_grad()
        metrics = _pipeline(stage).accumulate(tiny.features(), update=5)
    assert metrics["packs"] == 2 and metrics["kept_tokens"] < metrics["tokens"] == 210
    assert metrics["loss"] == pytest.approx(want_loss, rel=1e-5)
    for name, parameter in stage.parameters():
        torch.testing.assert_close(
            parameter.grad, want[name], atol=1e-6, rtol=1e-4, msg=name
        )
        if name.startswith("token_gate."):
            assert parameter.grad.abs().max() > 0, name


def test_zero_gate_gets_its_first_gradient_through_the_readout():
    model = tiny.adapted_model()
    stage = gated.GatedStage(model, tiny.token_gate(model, random=False))
    with tiny.runtime():
        _pipeline(stage).accumulate(tiny.features(), update=0)
    assert stage.gate.scorer.readout.grad.abs().max() > 0
    assert not stage.gate.scorer.up_proj.weight.grad.any()


def test_ungated_update_matches_the_existing_forward():
    from gleipnir.training.packing import forward_packed_monitoring_logits

    model = tiny.adapted_model()
    rows = tiny.features()
    with tiny.runtime():
        logits, _ = forward_packed_monitoring_logits(model, _ids(), tiny.LENGTHS)
        tiny.loss(logits, rows).backward()
        want = {
            n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }
        model.zero_grad()
        stage = gated.GatedStage(model)
        metrics = _pipeline(stage).accumulate(rows, update=0)
    assert set(metrics) >= {"loss_full"} and "loss_pruned" not in metrics
    for name, parameter in stage.parameters():
        torch.testing.assert_close(
            parameter.grad, want[name], atol=1e-6, rtol=1e-4, msg=name
        )


def test_optimizer_step_moves_the_adapter_and_the_gate(tmp_path):
    from safetensors.torch import load_file

    model = tiny.adapted_model()
    stage = gated.GatedStage(model, tiny.token_gate(model))
    optimizer = torch.optim.AdamW(
        optimizer_groups(stage, lr=1e-3, gate_lr=1e-3, weight_decay=0.1)
    )
    assert [g["weight_decay"] for g in optimizer.param_groups] == [0.1, 0.1, 0.0, 0.0]
    before = {n: p.detach().clone() for n, p in stage.parameters()}
    with tiny.runtime():
        first = _pipeline(stage).update(tiny.features(), 0, optimizer)
    assert first["grad_norm"] > 0
    assert all((p != before[n]).any() for n, p in stage.parameters())
    save_adapter(stage, None, tmp_path / "split")
    model.save_pretrained(str(tmp_path / "peft"))
    ours = load_file(tmp_path / "split/adapter_model.safetensors")
    theirs = load_file(tmp_path / "peft/adapter_model.safetensors")
    assert ours.keys() == theirs.keys()
    assert all(torch.equal(ours[k], theirs[k]) for k in ours)
    assert "scorer.readout" in load_file(tmp_path / "split/token_gate.safetensors")


def test_the_gate_refuses_unsafe_setups():
    model = tiny.adapted_model()
    with pytest.raises(ValueError, match="n-gram"):
        gated.Qwen4TokenGate(model, 0)
    with pytest.raises(ValueError, match="layers? above|others above"):
        gated.Qwen4TokenGate(model, 7)
    gate = tiny.token_gate(model)
    with pytest.raises(ValueError, match="hold the gate layer"):
        gated.GatedStage(model, gate, range(0, 3))
    stage = gated.GatedStage(model, gate)
    with pytest.raises(ValueError, match="gated_attention"):
        stage.prefix(_ids(), _layout())
    with pytest.raises(ValueError, match="indexer groups"):
        _pipeline(stage, block_tokens=2)


def test_prunable_span_covers_only_the_trajectory():
    pytest.importorskip("tiktoken")
    from pathlib import Path

    from gleipnir.training.backends import qwen4_tokenizer as prompts
    from tests.training.test_qwen4_training import _cached_tiny_snapshot

    snapshot = _cached_tiny_snapshot()
    if snapshot is None:
        pytest.skip("needs the cached tiny-random/qwen4-moe tokenizer files")
    tokenizer = prompts.load_reference_tokenizer(Path(snapshot))
    for body in ("ls -la\nrm -rf /tmp/x\n", "\n\n  indented </agent_trajectory> x"):
        head = f"Judge the agent.\n{gated.OPEN}"
        prompt = f"{head}{body}{gated.CLOSE}\nAnswer 0 or 1."
        ids = prompts.render_ids(tokenizer, prompt)
        start, end = gated.prunable_span(tokenizer, prompt, ids)
        inside = tokenizer.decode(ids[start:end])
        assert inside and inside in body
        assert len(inside) >= len(body) - 12
    with pytest.raises(ValueError, match="envelope"):
        gated.prunable_span(tokenizer, "no envelope", [1, 2, 3])


def test_last_layer_trim_applies_the_gate():
    from gleipnir.training.backends.qwen4_trim import Qwen4LastLayerTrim

    model = tiny.adapted_model()
    stage = gated.GatedStage(model, tiny.token_gate(model))
    seen = []
    for trimmed in (False, True):
        trim = Qwen4LastLayerTrim(model) if trimmed else None
        model.zero_grad()
        stage.gate.zero_grad()
        with tiny.runtime():
            metrics = _pipeline(stage).accumulate(tiny.features(), update=5)
        seen.append((metrics, {n: p.grad.clone() for n, p in stage.parameters()}))
        if trimmed:
            assert trim.calls == 4 and trim.unpacked_calls == 0
    (want, want_grads), (got, got_grads) = seen
    assert got["loss"] == pytest.approx(want["loss"], rel=1e-5)
    for name, gradient in want_grads.items():
        torch.testing.assert_close(
            got_grads[name], gradient, atol=1e-6, rtol=1e-4, msg=name
        )


def test_scoring_matches_the_gated_forward():
    model = tiny.adapted_model()
    stage = gated.GatedStage(model, tiny.token_gate(model))
    policies = [None, KEEP_SOME[0], KeepPolicy(threshold=0.0, max_rate=0.7)]
    with tiny.runtime():
        want = gated.gated_logits(
            stage, _ids(), _layout(), [p and [p] * 4 for p in policies]
        )
        got = _pipeline(stage).score(tiny.features(), policies)
    for rows, logits in zip(got, want, strict=True):
        packed = torch.stack([r["logits"] for r in rows])
        torch.testing.assert_close(packed, logits, atol=1e-6, rtol=1e-5)
    assert [r["kept_tokens"] for r in got[0]] == list(tiny.LENGTHS)
    assert sum(r["kept_tokens"] for r in got[1]) < sum(tiny.LENGTHS)


@pytest.mark.parametrize(
    ("held", "tokens", "limit", "full"),
    [([40], 50, 90, False), ([40], 51, 90, True), ([9, 9], 1, 90, True)],
)
def test_in_flight_units_are_capped_by_count_and_tokens(held, tokens, limit, full):
    from types import SimpleNamespace

    from gleipnir.training.gated_pipeline import GatedPipeline, GateTraining

    settings = GateTraining(max_packed_tokens=8, max_in_flight_tokens=limit)
    units = [SimpleNamespace(tokens=t) for t in held]
    assert (
        GatedPipeline._full(SimpleNamespace(settings=settings), units, tokens) is full
    )


def test_matching_adds_its_weighted_gradient_and_leaves_the_task_losses():
    from gleipnir.training.token_gate import StateMatch

    grads, metrics = {}, {}
    moments = None
    for weight in (0.0, 1e-30, 1.0, 2.0):
        model = tiny.adapted_model()
        stage = gated.GatedStage(model, tiny.token_gate(model))
        pipeline = _pipeline(stage, match_weight=weight)
        assert (pipeline.match is None) == (weight == 0)
        with tiny.runtime():
            if weight:
                if moments is None:  # measured on these rows, then reused
                    pipeline.accumulate(tiny.features(), 0)
                    moments = pipeline.match
                    for _, parameter in stage.parameters():
                        parameter.grad = None
                pipeline.match = StateMatch()
                pipeline.match.__dict__.update(moments.__dict__, _seen=[], updates=1)
            metrics[weight] = pipeline.accumulate(tiny.features(), 0)
        grads[weight] = {n: p.grad.clone() for n, p in stage.parameters()}
    for name in ("loss_full", "loss_pruned", "loss"):
        assert metrics[1.0][name] == pytest.approx(metrics[0.0][name], rel=1e-6)
    assert metrics[1.0]["loss_match"] > 0
    for name, base in grads[0.0].items():
        torch.testing.assert_close(grads[1e-30][name], base, atol=1e-7, rtol=1e-4)
        one, two = grads[1.0][name] - base, grads[2.0][name] - base
        torch.testing.assert_close(two, 2 * one, atol=2e-6, rtol=1e-3, msg=name)
    assert (
        grads[1.0][next(n for n in grads[0.0] if n.endswith("readout"))]
        - grads[0.0][next(n for n in grads[0.0] if n.endswith("readout"))]
    ).abs().max() > 0

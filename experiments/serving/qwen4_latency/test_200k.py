"""CPU tests of the 200K-tokens/s kernels' Python side (no library, no vLLM)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from experiments.serving.qwen4_latency import (  # noqa: E402
    expert_fp8,
    hc_fp8,
    qsa_select,
    shared_fold,
)


def test_stream_scale_never_saturates() -> None:
    weight = torch.tensor([-0.5, 0.2, 7.09]).to(torch.bfloat16)
    scale = hc_fp8.stream_scale(weight)
    bound = hc_fp8.HIDDEN**0.5 * float((1 + weight.float()).abs().max())
    assert bound * scale <= hc_fp8.E4M3_MAX < 2 * bound * scale


def test_down_weight_round_trips_within_e4m3_precision() -> None:
    torch.manual_seed(0)
    weight = torch.randn(272, 64) * 0.01
    w8, scale = hc_fp8.quantize_down_weight(weight)
    assert w8.shape == (260, 64) and w8.dtype == torch.float8_e4m3fn
    error = (w8.float() * scale - weight[:260]).abs()
    assert bool((error <= weight[:260].abs() / 16 + scale * 2**-10).all())


def test_nvfp4_copy_goes_only_to_the_learned_consumer(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(hc_fp8, "FP4_TARGETS", {})
    module, out = object(), torch.zeros(3, hc_fp8.HIDDEN, dtype=torch.bfloat16)
    gscale, copy = torch.full((256,), 5.0), (torch.zeros(1), torch.zeros(1))
    # First pass: nothing to hand over, the consumer is learned.
    hc_fp8.remember(module, out, None, None)
    assert hc_fp8.lookup_nvfp4(out.clone(), gscale, False, None) is None
    assert not hc_fp8.FP4_TARGETS  # another tensor is not the mix's output
    assert hc_fp8.lookup_nvfp4(out, gscale, False, None) is None
    target = hc_fp8.FP4_TARGETS[id(module)]
    assert target[:2] == (hc_fp8.LINEAR, 5.0)
    # Second pass: the copy goes out once, and only for that scale and layout.
    hc_fp8.remember(module, out, copy, target)
    assert hc_fp8.lookup_nvfp4(out, gscale, False, None) is copy
    assert hc_fp8.lookup_nvfp4(out, gscale, False, None) is None
    hc_fp8.remember(module, out, copy, target)
    assert hc_fp8.lookup_nvfp4(out, gscale, True, None) is None
    hc_fp8.remember(module, out, copy, target)
    assert hc_fp8.lookup_nvfp4(out, gscale.clone(), False, None) is None


def test_block_table_columns_cover_the_longest_prompt() -> None:
    assert qsa_select.tiles_needed(1, 8448, 4) == 1
    assert qsa_select.tiles_needed(256, 8448, 4) == 1
    assert qsa_select.tiles_needed(257, 8448, 4) == 2
    assert qsa_select.tiles_needed(10**6, 8448, 4) == 132


def test_scale_headroom_is_a_power_of_two_that_fits() -> None:
    assert shared_fold.scale_headroom(4.0, 3.0) == 1.0
    assert shared_fold.scale_headroom(4.0, 4.0) == 1.0
    assert shared_fold.scale_headroom(4.0, 9.0) == 4.0


def test_shared_expert_is_appended_to_the_routing() -> None:
    ids = torch.tensor([[3, 7], [1, 2]], dtype=torch.int32)
    weights = torch.tensor([[0.75, 0.25], [0.5, 0.5]], dtype=torch.bfloat16)
    stock = SimpleNamespace(global_num_experts=256)
    assert shared_fold.append_shared(stock, ids, weights) == (ids, weights)
    gate = torch.tensor([[0.1], [0.9]])
    folded = SimpleNamespace(global_num_experts=260, _gleipnir_gate=gate)
    new_ids, new_weights = shared_fold.append_shared(folded, ids, weights)
    assert new_ids.tolist() == [[3, 7, 256], [1, 2, 256]]
    assert new_ids.dtype == torch.int32
    assert torch.equal(new_weights[:, 2:], gate)
    with pytest.raises(RuntimeError):  # the gate is used once
        shared_fold.append_shared(folded, ids, weights)


def test_conversation_turns_keep_the_closing_question():
    from experiments.serving.qwen4_latency.regular_serving import (
        common_tail,
        conversations,
    )

    tail = [901, 902, 903, 904, 905]
    rows = [
        {"id": str(i), "prompt_tokens": n + 5, "prompt": [i] * n + tail}
        for i, n in enumerate((100, 200, 300))
    ]
    assert common_tail([r["prompt"] for r in rows]) == 5
    talks = conversations(rows, count=3)
    lengths = [len(t) for t in talks[1]]
    assert lengths == sorted(set(lengths)) and lengths[-1] == 205
    assert all(turn[-5:] == tail for talk in talks for turn in talk)
    assert talks[2][-1] == rows[2]["prompt"]


def test_checkpoint_metadata_is_shared_only_between_like_prefills():
    from types import SimpleNamespace as NS

    from experiments.serving.qwen4_latency.prefix_metadata import (
        checkpoint_rows,
        reusable,
    )

    offsets, slots = checkpoint_rows({1: (4224, 17)}, 3)
    assert offsets == [0, 4224, 0] and slots == [0, 17, 0]

    def metadata(**changes):
        base = {
            "checkpoint": NS(offsets=[0, 4224, 0]),
            "flashinfer_checkpoint_plan": object(),
            "num_decodes": 0,
            "num_spec_decodes": 0,
            "spec_sequence_masks_cpu": None,
        }
        return NS(**{**base, **changes})

    assert reusable(metadata(), offsets)
    assert not reusable(metadata(), [0, 2112, 0])
    assert not reusable(metadata(checkpoint=None), offsets)
    assert not reusable(metadata(num_decodes=1), offsets)
    assert not reusable(metadata(flashinfer_checkpoint_plan=None), offsets)


def test_long_prompts_have_the_length_and_the_question():
    from experiments.serving.qwen4_latency.regular_serving import long_prompts

    tail = [901, 902, 903, 904, 905]
    rows = [{"prompt": [i] * n + tail} for i, n in enumerate((30, 50))]
    prompts = long_prompts(rows, (100, 333))
    assert [len(p) for p in prompts] == [100, 333]
    assert all(p[-5:] == tail and 901 not in p[:-5] for p in prompts)


def test_native_signatures_match_the_c_interface():
    """ctypes passes a wrong argument list silently."""
    import re

    folder = Path(__file__).parent
    declared = {
        name: len(args.split(","))
        for source in (folder / "csrc").glob("*.cu")
        for name, args in re.findall(
            r'extern "C" int (gleipnir_\w+)\(([^)]+)\)', source.read_text()
        )
    }
    native = (folder / "native.py").read_text()
    pointer = dict.fromkeys(("ptr", "i64", "f32"), 0)
    for name, args in re.findall(r"lib\.(\w+)\.argtypes = (.+?\])\n", native, re.S):
        types = eval(args.split("#")[0], {"ctypes": __import__("ctypes")} | pointer)
        assert len(types) == declared[name], name


def test_expert_rows_reach_the_e4m3_sum(monkeypatch):
    calls = []
    monkeypatch.setattr(expert_fp8, "observed", None)
    monkeypatch.setattr(
        "experiments.serving.qwen4_latency.native.call",
        lambda name, *args: calls.append((name, args)),
    )
    gemm = expert_fp8._wrap_gemm(lambda **kw: calls.append(("gemm", kw)))
    finalize = expert_fp8._wrap_finalize(lambda *args: calls.append(("stock", args)))

    def moe(tokens, layer):
        calls.clear()
        expert_fp8.select(layer)
        rows = torch.zeros(tokens * 9, 2048, dtype=torch.bfloat16)
        scales = torch.zeros(tokens, 9)
        gemm(
            alpha="stock",
            out=rows,
            out_dtype="bfloat16",
            token_final_scales=scales,
            use_fused_finalize=False,
        )
        out, index = rows[:tokens], torch.zeros(tokens, 9, dtype=torch.int32)
        finalize(rows, out, index, scales, tokens, 9, True, True)
        return rows, [name for name, _ in calls]

    monkeypatch.setenv("GLEIPNIR_EXPERT_FP8_MIN_TOKENS", "8")
    layer = SimpleNamespace(_gleipnir_range=0.5, _gleipnir_alpha="scaled")
    rows, names = moe(8, layer)
    assert names == ["gemm", "gleipnir_moe_finalize_fp8"]
    sent = calls[0][1]
    assert sent["alpha"] == "scaled" and sent["out_dtype"] == "float8_e4m3fn"
    assert sent["out"].shape == rows.shape and sent["out"].is_contiguous()
    assert sent["out"].data_ptr() == rows.data_ptr()
    # tokens, k, range, tokens per block, dependent launch, expanded rows
    assert calls[1][1][4:] == (8, 9, 0.5, expert_fp8.TOKENS_PER_BLOCK, 1, 1)
    # Short prompts, and layers without a range, keep BF16 throughout.
    for tokens, other in ((7, layer), (8, SimpleNamespace(_gleipnir_range=None))):
        _, names = moe(tokens, other)
        assert names == ["gemm", "stock"] and calls[0][1]["alpha"] == "stock"
    monkeypatch.setenv("GLEIPNIR_EXPERT_FINALIZE", "1")
    assert moe(7, layer)[1] == ["gemm", "gleipnir_moe_finalize"]


def test_expert_range_is_bounded():
    assert expert_fp8.output_range(64.0) == 0.25
    for amax in (0.0, 2.0**15):
        with pytest.raises(ValueError):
            expert_fp8.output_range(amax)

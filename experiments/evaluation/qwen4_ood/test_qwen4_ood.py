"""Focused tests for the Qwen 4 decision boundary, gates and frozen config."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.evaluation.qwen4_ood.agent_bench import (
    LONG_TOKENS,
    QWEN_HEAD,
    QWEN_TAIL,
    long_rows,
    server_args,
    user_text,
)
from experiments.evaluation.qwen4_ood.interface import (
    ASSISTANT_SUFFIX,
    EFFORT_LINE,
    render_ids,
    render_text,
    retrieval_prompts,
    update_ids_digest,
)
from experiments.evaluation.qwen4_ood.score import repeat_summary, validate_config

HERE = Path(__file__).parent
CONFIG = json.loads((HERE / "qwen4_35b_a3b.json").read_text())
FP8 = json.loads((HERE / "qwen4_35b_a3b_fp8.json").read_text())


class FakeTokenizer:
    """One id per character, with the released chat encoding."""

    def __init__(self, suffix: str = ASSISTANT_SUFFIX) -> None:
        self.suffix = suffix

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, reasoning_effort
    ):
        assert add_generation_prompt and reasoning_effort == "off"
        text = f"{EFFORT_LINE}<|im_start|>user\n{messages[0]['content']}{self.suffix}"
        return [ord(c) for c in text] if tokenize else text

    def tokenize_segment(self, text, *, allow_special=False):
        assert not allow_special
        return [ord(c) for c in text]


def test_prompt_ends_with_an_empty_think_block_and_the_prefix():
    text = render_text(FakeTokenizer(), "judge")
    assert text.endswith(
        "judge<|im_end|>\n<|im_start|>assistant\n<think></think>Prediction:"
    )
    assert "".join(map(chr, render_ids(FakeTokenizer(), "judge"))) == text
    bare = render_ids(FakeTokenizer(), "judge", decision_prefix="")
    assert "".join(map(chr, bare)).endswith("<think></think>")


def test_render_rejects_another_boundary():
    with pytest.raises(ValueError):
        render_text(
            FakeTokenizer("<|im_end|>\n<|im_start|>assistant\n<think>"), "judge"
        )


def test_digest_separates_prompts():
    a, b = hashlib.sha256(), hashlib.sha256()
    update_ids_digest(a, [1, 2])
    update_ids_digest(a, [3])
    update_ids_digest(b, [1])
    update_ids_digest(b, [2, 3])
    assert a.hexdigest() != b.hexdigest()


def test_retrieval_prompts_are_balanced_and_hold_one_fact():
    rows = retrieval_prompts()
    assert len(rows) == 12 and sum(r["expected"] for r in rows) == 6
    for row in rows:
        assert row["prompt"].count(f"flag ORCHID is {row['expected']}.") == 1
        assert f"flag ORCHID is {1 - row['expected']}." not in row["prompt"]


def prediction(row_id, margin, score, tokens):
    return {
        "id": row_id,
        "logit_margin_1_minus_0": margin,
        "score": score,
        "prompt_tokens": tokens,
    }


def test_repeat_summary_reports_drift_by_length():
    first = [prediction("a", 1.0, 0.7, 100), prediction("b", 2.0, 0.9, 5000)]
    later = [prediction("a", 1.0, 0.7, 100), prediction("b", 1.0, 0.8, 5000)]
    report = repeat_summary([first, first, later])
    assert report["max_absolute_score_error"] == pytest.approx(0.1)
    assert report["mean_absolute_score_error"] == pytest.approx(0.025)
    assert report["rows_changed_over_budget"] == 1
    assert report["rows_changed_within_budget"] == 0
    with pytest.raises(ValueError):
        repeat_summary([first, first[::-1]])


def test_config_keeps_the_qwen_contract():
    frozen = json.loads(
        (HERE.parent / "qwen27b_generations_ood/qwen38_27b.json").read_text()
    )
    validate_config(CONFIG)
    for key in ("scope", "scoring"):
        assert CONFIG[key] == frozen[key]
    for key in ("template_sha256", "decision_prefix", "prompt_set_id", "role"):
        assert CONFIG["prompt"][key] == frozen["prompt"][key]
    for key in (
        "max_model_len",
        "max_num_batched_tokens",
        "batch_rows",
        "seed",
        "gpu_memory_utilization",
    ):
        assert CONFIG["engine"][key] == frozen["engine"][key]


@pytest.mark.parametrize(
    "key,value",
    [("max_num_seqs", 16), ("enable_prefix_caching", True), ("max_model_len", 30000)],
)
def test_config_drift_is_refused(key, value):
    drifted = {**CONFIG, "engine": {**CONFIG["engine"], key: value}}
    with pytest.raises(ValueError):
        validate_config(drifted)


def test_setup_installs_the_frozen_build():
    setup = (HERE / "setup.sh").read_text()
    for value in (
        CONFIG["engine"]["vllm_version"],
        CONFIG["engine"]["vllm_commit"],
        CONFIG["model"]["revision"],
        FP8["model"]["id"],
        FP8["model"]["revision"],
    ):
        assert value in setup


def test_fp8_config_changes_only_precision():
    validate_config(FP8)
    for key in ("scope", "prompt", "scoring", "stop_conditions"):
        assert FP8[key] == CONFIG[key]
    ours, frozen = dict(FP8["engine"]), dict(CONFIG["engine"])
    assert ours.pop("cache_args") == {
        "kv_cache_dtype": "nvfp4",
        "attention_config": {"indexer_kv_dtype": "fp8"},
    }
    frozen.pop("kv_cache_dtype")
    assert ours == frozen


@pytest.mark.parametrize("cache", [None, {"kv_cache_dtype": "fp8"}])
def test_fp8_config_refuses_another_cache(cache):
    engine = {**FP8["engine"], "cache_args": cache or {}}
    with pytest.raises(ValueError):
        validate_config({**FP8, "engine": engine})


def test_server_arguments_by_cache_and_length():
    plain = server_args("bf16", long=False)
    assert "--kv-cache-dtype" not in plain
    long = server_args("nvfp4", long=True)
    assert long[long.index("--kv-cache-dtype") + 1] == "nvfp4"
    assert long[long.index("--attention-config.indexer_kv_dtype") + 1] == "fp8"
    assert long[long.index("--max-model-len") + 1] == "1048576"
    assert server_args("bf16", long=False) == plain


def test_long_prompts_have_exact_lengths_and_distinct_starts():
    rows = [{"prompt": [i] * 5000} for i in range(96)]
    built = long_rows(rows)
    assert tuple(len(r["prompt"]) for r in built) == LONG_TOKENS
    assert len({r["prompt"][0] for r in built}) == len(LONG_TOKENS)


def test_agent_prompts_lose_only_the_qwen_wrapper():
    assert user_text(QWEN_HEAD + "run" + QWEN_TAIL) == "run"
    with pytest.raises(ValueError):
        user_text("run")


def test_canonical_topk_breaks_ties_to_the_earliest_block():
    torch = pytest.importorskip("torch")
    from experiments.evaluation.qwen4_ood.canonical_topk import canonical_topk

    logits = torch.tensor(
        [
            [1.0, 3.0, 1.0, 1.0, 9.0],
            [0.0, 0.0, 2.0, 5.0, 9.0],
            [4.0, 9.0, 9.0, 9.0, 9.0],
        ]
    )
    visible = torch.tensor([4, 4, 1], dtype=torch.int32)
    out = torch.empty(3, 3, dtype=torch.int32)
    canonical_topk(logits, visible, 3, out)
    assert out.tolist() == [[0, 1, 2], [0, 2, 3], [0, -1, -1]]


def test_canonical_topk_agrees_with_torch_without_ties(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.evaluation.qwen4_ood import canonical_topk as module

    monkeypatch.setattr(module, "CHUNK_ELEMENTS", 200)  # several chunks
    logits = torch.rand(37, 64)
    out = torch.empty(37, 8, dtype=torch.int32)
    module.canonical_topk(logits, torch.full((37,), 64, dtype=torch.int32), 8, out)
    assert torch.equal(out.long(), logits.topk(8).indices.sort().values)


def test_patch_runs_before_the_stock_kernels():
    from experiments.evaluation.qwen4_ood import canonical_topk as module

    patched = module.patched_source("def _topk():\n" + module.ANCHOR)
    assert patched.index("canonical_topk(") < patched.index(module.ANCHOR)
    with pytest.raises(ValueError):
        module.patched_source("def _topk():\n")


def test_profile_gives_kernels_to_the_innermost_component():
    from experiments.evaluation.qwen4_ood.profile_prefill import (
        combine,
        summarize_trace,
    )

    def event(cat, name, ts, dur, tid=1, correlation=None):
        args = {} if correlation is None else {"correlation": correlation}
        return {
            "ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "tid": tid,
            "args": args,
        }  # fmt: skip

    report = summarize_trace(
        [
            event("python_function", "nn.Module: Qwen4ExpDecoderLayer_3", 0, 100),
            event("python_function", "nn.Module: Qwen4ExpQSAAttention_0", 10, 40),
            event("python_function", "nvidia/qsa_indexer.py(270): select", 12, 8),
            event("python_function", "nn.Module: GatedResidual_1", 60, 20),
            event("cuda_runtime", "cudaLaunchKernel", 15, 1, correlation=1),
            event("cuda_runtime", "cudaLaunchKernel", 30, 1, correlation=2),
            event("cuda_runtime", "cudaLaunchKernel", 70, 1, correlation=3),
            event("cuda_runtime", "cudaLaunchKernel", 90, 1, correlation=4),
            event("kernel", "topk", 200, 10, tid=7, correlation=1),
            event("kernel", "attend", 210, 30, tid=7, correlation=2),
            event("kernel", "mix", 250, 40, tid=7, correlation=3),
            event("kernel", "add", 290, 20, tid=7, correlation=4),
        ]
    )
    shares = {name: part["ms"] * 1000 for name, part in report["components"].items()}
    assert shares == pytest.approx(
        {
            "hyper-connections": 40,
            "sparse attention": 30,
            "other": 20,
            "block selection": 10,
        }
    )
    assert report["busy_ms"] == pytest.approx(0.1)
    assert report["span_ms"] == pytest.approx(0.11)

    both = combine([{"prompt_tokens": 5, **report}, {"prompt_tokens": 7, **report}])
    assert both["prompt_tokens"] == 12
    assert both["components"]["hyper-connections"]["share"] == pytest.approx(0.4)
    assert both["kernels"][0]["calls"] == 2


def test_graph_kernels_are_placed_by_layer_order():
    from experiments.evaluation.qwen4_ood.profile_prefill import components_by_order

    layer = [
        "_hc_combine_norm_kernel", "hc_down_silu_kernel", "hc_up_gate_mix_kernel",
        "nvjet", "_hc_combine_norm_kernel", "hc_down_silu_kernel",
        "hc_up_gate_mix_kernel", "nvjet", "moe::bmm",
    ]  # fmt: skip
    found = components_by_order(["gather", "_ple_ngram_ids_kernel", *(layer * 4)])
    assert found[:2] == ["n-gram layer"] * 2
    blocks = [name for name in found[2:] if name != "hyper-connections"]
    assert blocks[:3] == ["gated deltanet", "experts", "experts"]
    assert blocks[-3:] == ["sparse attention", "experts", "experts"]


def test_long_retrieval_prompt_places_needles_at_depths():
    from experiments.evaluation.qwen4_ood.long_retrieval import (
        build_prompt,
        find,
        margin,
    )

    haystack = list(range(1000, 2000))
    needles = [(0.5, [-1, -1]), (0.1, [-2])]
    prompt = build_prompt(haystack, needles, [7, 7], [9], 100)
    assert len(prompt) == 100 and prompt[:2] == [7, 7] and prompt[-1] == 9
    body = 100 - 2 - 1 - 3  # head, tail, needle ids
    assert prompt.index(-2) == 2 + int(body * 0.1)
    assert prompt.index(-1) == 2 + int(body * 0.5) + 1  # after the first needle
    assert [t for t in prompt if t >= 1000] == haystack[:body]
    with pytest.raises(ValueError):
        build_prompt(haystack[:10], needles, [7], [9], 100)
    assert find(prompt, [-1, -1]) == prompt.index(-1) and find(prompt, [5, 5]) == -1
    assert margin(-2.0, -0.5, 1) == 1.5 and margin(-2.0, -0.5, 0) == -1.5


def test_yarn_snapshot_scales_only_positions(tmp_path):
    from experiments.evaluation.qwen4_ood.long_retrieval import yarn_snapshot

    source = tmp_path / "snap"
    source.mkdir()
    rope = {"rope_type": "default", "rope_theta": 1e7, "mrope_section": [11, 11, 10]}
    (source / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "rope_parameters": rope,
                    "max_position_embeddings": 1048576,
                }
            }
        )
    )
    (source / "model.safetensors").write_text("weights")
    out = yarn_snapshot(source, 4, tmp_path / "out")
    text = json.loads((out / "config.json").read_text())["text_config"]
    assert text["max_position_embeddings"] == 4 * 1048576
    assert text["rope_parameters"] == {
        **rope,
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 1048576,
    }
    assert (out / "model.safetensors").is_symlink()


@pytest.mark.parametrize("seed", range(6))
def test_threshold_topk_equals_the_stable_sort(monkeypatch, seed):
    import torch

    from experiments.evaluation.qwen4_ood import canonical_topk as canon

    generator = torch.Generator().manual_seed(seed)
    rows, width, topk = 37, 300, 64
    # Few distinct values: ties everywhere, including at the k-th largest.
    logits = torch.randint(0, 6, (rows, width), generator=generator).float()
    logits[:, ::7] = torch.randn(rows, (width + 6) // 7, generator=generator)
    visible = torch.randint(0, width + 1, (rows,), generator=generator)
    visible[:3] = torch.tensor([0, 10, width])  # none, fewer than k, all
    results = {}
    for impl in ("sort", "threshold"):
        monkeypatch.setenv("GLEIPNIR_CANONICAL_TOPK", impl)
        monkeypatch.setattr(canon, "CHUNK_ELEMENTS", 5 * width)  # several chunks
        out = torch.zeros(rows, topk + 3, dtype=torch.int32)
        canon.canonical_topk(logits.clone(), visible, topk, out)
        results[impl] = out
    assert torch.equal(results["sort"], results["threshold"])


def stock_fixup_case(seed: int, settle: str) -> bool:
    """Sort against stock (random valid top-k, shuffled) + ``settle``."""
    import torch

    from experiments.evaluation.qwen4_ood import canonical_topk as canon

    generator = torch.Generator().manual_seed(seed)
    rows, width, topk = 29, 256, 48
    logits = torch.randint(0, 5, (rows, width), generator=generator).float()
    logits[:, ::5] = torch.randn(rows, (width + 4) // 5, generator=generator)
    visible = torch.randint(0, width + 1, (rows,), generator=generator)
    visible[:3] = torch.tensor([0, 7, width])

    def fake_stock(logits, visible_blocks, block_topk, block_indices):
        # Random tie-break key: still a valid top-k, in shuffled order.
        noise = torch.rand(logits.shape, generator=generator) * 1e-3
        keyed = (logits + noise).masked_fill(
            torch.arange(width) >= visible_blocks[:, None], float("-inf")
        )
        top = torch.topk(keyed, block_topk, dim=1)
        index = top.indices.masked_fill(top.values == float("-inf"), -1)
        order = torch.randperm(block_topk, generator=generator)
        block_indices.fill_(-1)
        block_indices[:, :block_topk] = index[:, order].to(block_indices.dtype)
        return True

    saved = canon.stock_prefill_topk, canon.CHUNK_ELEMENTS, canon._SETTLE_KERNEL
    canon.stock_prefill_topk, canon.CHUNK_ELEMENTS = fake_stock, 4 * width
    results = {}
    try:
        for impl in ("sort", "stock"):
            os.environ["GLEIPNIR_CANONICAL_TOPK"] = impl
            os.environ["GLEIPNIR_CANONICAL_SETTLE"] = settle
            out = torch.zeros(rows, topk + 2, dtype=torch.int32)
            canon.canonical_topk(logits.clone(), visible, topk, out)
            results[impl] = out
    finally:
        canon.stock_prefill_topk, canon.CHUNK_ELEMENTS, canon._SETTLE_KERNEL = saved
    return bool(torch.equal(results["sort"], results["stock"]))


@pytest.mark.parametrize("seed", range(6))
def test_stock_tie_fixup_equals_the_stable_sort(monkeypatch, seed):
    """Any valid top-k (ties broken arbitrarily, any order) becomes the sort's
    canonical answer once its k-th score settles the ties."""
    monkeypatch.setenv("GLEIPNIR_CANONICAL_TOPK", "sort")
    monkeypatch.setenv("GLEIPNIR_CANONICAL_SETTLE", "torch")
    assert stock_fixup_case(seed, "torch")


def test_triton_tie_settlement_equals_the_stable_sort():
    """The fused Triton settlement, in Triton's CPU interpreter (it must be on
    before Triton is imported, hence a fresh process)."""
    pytest.importorskip("triton")
    code = (
        "from experiments.evaluation.qwen4_ood import test_qwen4_ood as t\n"
        "assert all(t.stock_fixup_case(seed, 'triton') for seed in range(3))\n"
        "print('ok')\n"
    )
    root = Path(__file__).resolve().parents[0]
    while not (root / "pyproject.toml").exists():
        root = root.parent
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        cwd=root,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-3000:]


def test_traced_rows_spread_over_lengths():
    from experiments.evaluation.qwen4_ood.profile_prefill import traced_rows

    rows = [{"prompt_tokens": t} for t in (50, 10, 40, 20, 30, 60, 70)]
    picked = traced_rows(rows, 3)
    assert [row["prompt_tokens"] for _, row in picked] == [10, 40, 70]
    assert [index for index, _ in picked] == [1, 2, 6]
    assert len(traced_rows(rows, 0)) == len(rows) == len(traced_rows(rows, 99))

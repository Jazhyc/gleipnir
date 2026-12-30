"""Scores of prompts continued from a cached prefix, on one configuration.

    python -m experiments.serving.gleipnir2_h100.check_prefix PROFILE_JSON OUTPUT

A recorded CUDA graph replays with the lengths it was captured with, so a kernel
that takes the context length from the host would be wrong when a short new turn
extends a long cached one. For 12 long trajectories and new turns of 300 to
7,000 tokens: score the prompt cold, then again after its prefix was cached. Run
once with graphs and once without, and compare the two differences.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

TURNS = (300, 1100, 3000, 7000)


def main() -> None:
    from vllm import LLM, SamplingParams

    from experiments.evaluation.qwen4_ood.agent_bench import agent_rows
    from experiments.evaluation.qwen4_ood.interface import load_reference_tokenizer

    config = json.loads(Path(sys.argv[1]).read_text())
    path, engine = config["model"]["path"], config["engine"]
    tokenizer = load_reference_tokenizer(Path(path))
    rows = sorted(agent_rows(tokenizer), key=lambda row: -row["prompt_tokens"])[:12]
    llm = LLM(
        model=path, tokenizer=path, trust_remote_code=True, dtype="bfloat16",
        language_model_only=True, max_num_seqs=1, enable_prefix_caching=True,
        **{k: v for k, v in engine.items() if k != "cache_args"},
        **engine["cache_args"],
    )  # fmt: skip
    ids = [tokenizer.tokenize_segment(value)[0] for value in ("0", "1")]
    sampling = SamplingParams(
        max_tokens=1, temperature=0.0, logprobs=2,
        logprob_token_ids=ids, allowed_token_ids=ids,
    )  # fmt: skip

    def score(prompt: list[int]) -> tuple[float, int]:
        (result,) = llm.generate(
            [{"prompt_token_ids": prompt}], sampling, use_tqdm=False
        )
        top = result.outputs[0].logprobs[0]
        zero, one = (top[i].logprob for i in ids)
        return 1.0 / (1.0 + math.exp(zero - one)), result.num_cached_tokens or 0

    out = []
    for row in rows:
        prompt = row["prompt"]
        for turn in TURNS:
            llm.reset_prefix_cache()
            cold, zero_cached = score(prompt)
            llm.reset_prefix_cache()
            score(prompt[:-turn])
            warm, cached = score(prompt)
            line = {"tokens": len(prompt), "turn": turn, "cached": cached}
            line |= {"cold": cold, "warm": warm, "cold_cached": zero_cached}
            out.append(line)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
    diff = [abs(line["cold"] - line["warm"]) for line in out]
    print("cached", min(x["cached"] for x in out), max(x["cached"] for x in out))
    print("warm against cold: mean", sum(diff) / len(diff), "max", max(diff))


if __name__ == "__main__":
    main()

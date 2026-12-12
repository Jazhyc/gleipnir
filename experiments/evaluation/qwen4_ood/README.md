# Qwen4-35B-A3B on the strict OOD suite

Is [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) a better
base for the next large monitor than Inkling 2 Mini, the current selection
([decision](../../../docs/decisions/evaluation/inkling2_mini_next_base.md))?
It is a mixture-of-experts model with 35B parameters, 3B active per token, plus
a 20B n-gram table kept in host memory (Apache 2.0, released 2026-12-03,
revision `c93e56b8…`). Three of every four layers are Gated DeltaNet, as in our
Qwen models; the fourth uses sparse attention, where each token attends to at
most 2,048 earlier tokens (512 blocks of 4) chosen by a learned indexer. Unlike
Inkling it has BF16 weights and a supported mode without thinking.

This experiment scores the unadapted checkpoint under the contract of
[Inkling](../inkling_ood/README.md) and the
[Qwen 27B generations](../qwen27b_generations_ood/README.md), and measures its
speed on the 96 agent trajectories.

## Pre-registration (frozen 2026-12-12, before any scoring)

- **Hypothesis.** Its Mean-OOD pAUROC@20 is above Inkling's 0.8842.
- **Intervention.** The checkpoint, and what it forces: its chat encoding
  (effort line `Reasoning effort is set to off.`, empty `<think></think>`) and a
  vLLM nightly. Unchanged: the 6,395 rows, the full teacher prompt, the
  `Prediction:` prefix, literal `0`/`1` logprob scoring, 32,768 maximum length
  and batch tokens, seed 20260830. One arm, thinking off.
- **Runtime.** `0.35.0rc1.dev879+g926d5b192`, pinned by commit. Stable 0.35.0
  lacks `Qwen4MoeForConditionalGeneration` (vllm-project/vllm#71659, merged
  2026-12-04). BF16 weights, BF16 KV cache, no speculative decoding, no image
  inputs.
- **One sequence at a time, no prefix caching.** Scores of this family depend on
  batch composition (vllm-project/vllm#73173), as Inkling's did.
- **Token ids, not text.** Prompts are sent as ids from Qwen's reference
  tokenizer, whose files are hash-checked. Other tokenizers of this model can
  give other ids (vllm-project/vllm#73240).
- **Repeatability gate.** Above 2,048 tokens the engine's block selection can
  break ties differently between identical runs (vllm-project/vllm#67044, open;
  this build selects with FlashInfer's `gvr_2` on a B200), and an open fix
  changes the indexer's rounding (#73791). A 25-row canary (two rows per source
  and label, plus the longest prompt) is scored alone three times, the third in
  reverse order.
- **Retrieval gate.** Twelve synthetic prompts (6,786 and 22,466 tokens) hold
  one line to recall at 5%, 50% or 95% depth. It catches an engine that cannot
  see beyond the attention budget. It replaces a comparison with Transformers,
  which the user skipped for now (2026-12-12).
- **Baselines.** Inkling 2 Mini, effort none, 0.8842; Qwen3.8-27B 0.8901.
- **Reporting.** Mean-OOD pAUROC@20 (unweighted mean of six sources),
  per-source pAUROC@20 and AUROC, macro Brier, balanced accuracy, score ties,
  speed; the same quality metrics for prompts within and over 2,048 tokens, with
  the baselines on the same rows (sources with at least 20 rows per class).
- **Reading rule.** At least 0.8942 leads Inkling; at most 0.8742 trails;
  anything between is close and is rerun on a stable vLLM release before any
  change of base. The user decides. Nothing is tuned on these labels.
- **Stop conditions.** In [`qwen4_35b_a3b.json`](qwen4_35b_a3b.json): input,
  revision, tokenizer or id drift; truncation; a missing decision logprob; a
  repeated score moving by more than 0.02 on average or 0.05 at most; fewer than
  11 of 12 retrievals; missing or duplicate rows.
- **Compute.** User authorization 2026-12-12: one Runpod B200, terminated after
  collection.

### Amendment (2026-12-12, after the canary, before any full-suite score)

The stock engine failed the repeatability gate: 4 of 25 prompts changed between
identical single-prompt passes, all of them over 2,048 tokens, by at most 0.104
in score (mean 0.0026) and 0.875 nats. Retrieval was 12 of 12. The same gate
passed with every score bit-identical once `canonical_topk.py` made the sparse
attention's block selection deterministic (highest scores, ties to the earliest
block, ascending order), so tie-breaking in the stock GPU top-k is the cause.
The suite is therefore scored with that edit to the installed vLLM, checked by
hash. Gates and limits are unchanged, and no label was read. The agent
trajectories are timed on the stock kernels.

## Interface audit (`audit.py`, CPU only)

| | Qwen4-35B-A3B | Qwen3.8-27B | Inkling, effort none |
|---|---:|---:|---:|
| prompt tokens, total | 60,646,207 | 60,539,619 | 65,608,412 |
| prompt tokens, maximum | 30,394 | 30,382 | 37,996 |
| decision tokens `0` / `1` | 15 / 16 | 15 / 16 | 15 / 16 |

- 5,079 of the 6,395 prompts are longer than 2,048 tokens.
- All 1,499 Rogue Eval prompts contain literal `<|endoftext|>`. This tokenizer
  reads it as text; Qwen3.8's and Inkling's read it as a special token, so that
  source is not perfectly matched.

## Commands

```bash
python -m experiments.evaluation.qwen4_ood.audit <tokenizer directory>  # transformers + tiktoken
# on the Pod, after syncing the code, the OOD input and the serving workload
experiments/evaluation/qwen4_ood/setup.sh
experiments/evaluation/qwen4_ood/run.sh        # gates, full suite, agent trajectories
PYTHONPATH=src:. python -m experiments.evaluation.qwen4_ood.compare     # on the VPS
```

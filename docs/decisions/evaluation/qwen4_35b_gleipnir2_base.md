# Qwen4-35B-A3B as the base of Gleipnir 2

Status: current.
Date: 2026-12-12 (name added 2026-12-16, context target changed 2026-12-30)

User selection, 2026-12-12: `Qwen/Qwen4-35B-A3B` (revision `c93e56b8…`, Apache
2.0) is the base model of Gleipnir 2, replacing
[Inkling 2 Mini](inkling2_mini_next_base.md), selected on 2026-11-23. The user
gave the upgrade path and long-context processing as reasons. The larger base is
a future open Qwen 4 Flash; the user ruled out Qwen3.8-Flash-Next, the earlier
preview of the architecture.

**Name: user decision, 2026-12-16.** The monitor trained from Qwen4-35B-A3B
is **Gleipnir 2 35B**, so far the only model of the Gleipnir 2 family. It is
not released on Hugging Face yet; release work began on 2026-12-30, after the
[three-seed average](../../../experiments/training/gleipnir2_first_round/README.md).

**Context target: user decision, 2026-12-30.** The release covers the native
1,048,576-token window. The 4M-token target below is dropped for lack of
funding, as are the 1% and 0.1% FPR thresholds.

**Earlier context targets (2026-12-16, dropped).** The full release
targeted 4M-token sessions; 10M was an aspirational goal, for agents expected to
run at that range. The native window is 1,048,576 positions, so both need
position scaling (YaRN about ×4 and ×10), which is unvalidated for this model.
Projected from the 2026-12-12 B200 long-prompt timings (FP8 recipe): a full
prefill takes about 1.8 min at 4M and 8 min at 10M, as the indexer's cost
grows with context; with prefix caching a new token costs about 26 µs at 4M
and 50 µs at 10M, against 10 µs for short prompts. The NVFP4 cache needs
about 26 GB per 4M-token session and 64 GB per 10M, so one GPU holds either.
Release evidence still to define: retrieval at those lengths and scored long
sessions.

**Evidence** ([experiment](../../../experiments/evaluation/qwen4_ood/README.md)), all on
the unadapted checkpoint:
- **Quality is lower, and accepted.** Strict OOD Mean-OOD pAUROC@20 0.8558 in
  BF16 and 0.8595 in the FP8 recipe, against 0.8842 for Inkling and 0.8901 for
  Qwen3.8-27B. It trails Inkling by the screen's frozen rule and under-flags at
  0.5.
- **Speed.** 7.0 requests/s one at a time and 8.5 at 8 concurrent on the 96
  agent trajectories, against Inkling's 4.3 and 5.6, on a stock vLLM nightly.
- **Long context.** Native 1M-token window; a 1M-token prompt takes 15.8 s on one
  B200, whose cache holds 15 to 23 million tokens.
- **Training access.** Unlike Inkling, it ships BF16 weights.

**Serving setup for further work:** the official FP8 checkpoint with
`--kv-cache-dtype nvfp4` and `--attention-config.indexer_kv_dtype fp8`.

**Open.** None of these is settled:
- No adapter has been trained, and whether it trains better than Inkling is
  unknown. Training support for the sparse attention, the hyper-connections, the
  routed experts and the 4-bit KV cache is unverified.
- ID was not scored, and scores were not compared with the Transformers
  implementation.
- vLLM support exists only in nightlies (stable from 0.36). Stock block selection
  is not repeatable above 2,048 tokens, which `canonical_topk.py` fixes for
  scoring, and scores can depend on batch composition.
- Serving is not optimized. The routed experts' FP8 products (25% of GPU time)
  run at half the rate of the BF16 Gated DeltaNet projections.

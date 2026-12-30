# Gleipnir 2 35B on an H100 with stable vLLM

Status: completed.
Date: 2026-12-30.

One Lambda H100 SXM5, vLLM 0.36.0, NVFP4 KV cache, FP8 indexer cache, n-gram
table on the GPU, seed 2. Commands and files:
[experiment](../../../experiments/serving/gleipnir2_h100/README.md).

**Result.** The final stack serves the 96 agent trajectories (one text request
at a time) at **64.1K prompt tokens/s**, about $0.0212 per million at $4.89/h,
p50 157 ms and p95 417 ms. Stock kernels served 43.8K. It keeps detection
quality by the rule frozen before scoring:

| Macro pAUROC@20 | BF16 merge | H100 stack | Rule |
|---|---|---|---|
| ID (3,012 rows) | 0.9207 | **0.9185** | at least 0.9107: passes |
| OOD (6,395 rows) | 0.8994 | **0.8973** | drop over 0.01 is a cost: none |

At threshold 0.5, 49 ID and 105 OOD decisions flip (mean score difference 0.024
and 0.023, max 0.33 and 0.41). AUROC is 0.9809 (0.9812) on ID and 0.9529
(0.9524) on OOD. The weakest OOD source stays SHADE-Arena, at 0.538.

## Final stack

Block-FP8 experts and dense projections, DeepGEMM experts, grouped sparse
attention, FP8 hyper-connections from 4K tokens, CUDA graphs up to 8K tokens,
and our block selection above 262K tokens. Offline on the 96 trajectories, with
score differences to the FP8-projection row:

| Configuration | Prompt tokens/s | Mean / max score difference |
|---|---|---|
| FP8 experts, BF16 projections | 55.8K | 0.016 / 0.155 |
| **+ FP8 dense projections** | 58.9K | - |
| that + DeepGEMM experts | 60.4K | 0.015 / 0.093 |
| that + CUDA graphs to 32K tokens | 60.0K | 0.009 / 0.067 |
| that + exact hyper-connection kernels | 58.8K | exact |
| that + FP8 hyper-connections | 61.5K | 0.015 / 0.185 |
| that + Gated DeltaNet's long path from 2,048 tokens | 58.3K | 0.005 / 0.138 |
| that + shared expert folded into the routed kernel | 58.9K | 0.013 / 0.155 |
| fold with DeepGEMM experts | 60.5K | 0.010 / 0.122 |
| that + host-side patches | 59.4K, nothing served | exact |
| **Final stack** | **65.7K** | 0.013 / 0.155 |

"that" is the FP8-projection row; each change is alone.

- **Graphs** take prompts under 4K tokens from 97 to 63 ms and 4-8K from 109 to
  102 ms; longer ones gain nothing. Attention runs outside the graphs, so its
  context length is current: scores of turns continued from a cached prefix
  move no more with graphs than without (`check_prefix.py`, max 0.053 in both).
- **The shared expert** does fold into the block-FP8 routed kernel, but gives
  no speedup; its own GEMMs were only about 2.5% of GPU time.
- **Block selection** is 42% of GPU time at 1M tokens. vLLM reads a token's whole
  score row back for its top 512, and our canonical ties read it again; in real
  text the chosen blocks sit in 3-11% of the 64-block tiles. We store each tile's
  maximum while scoring and read only tiles that can hold a chosen block. The
  result equals the stock selection on nine captured layers and on synthetic keys.
  A 1,048,000-token prompt takes 28.0 s instead of 32.4 s with the same score.
  Below 262K tokens the stock path is as fast or faster, so the 96 trajectories
  do not change. Scoring every block remains (21% of the time).
- **Not kept:** running grouped attention in slices above 512K tokens (28.5 s
  against 28.0 s at 1M).

## First rental: BF16 projections

Offline passes (median of three; 1,194,381 prompt tokens). Every configuration
repeats exactly. Differences are against the first row's scores.

| Configuration | Time | Prompt tokens/s | Mean / max score difference |
|---|---|---|---|
| Stock kernels, n-gram table in host memory | 26.0 s | 45.9K | - |
| Gated-norm patch only | 25.7 s | 46.5K | exact |
| N-gram table on the GPU only (`hbm`) | 25.6 s | 46.6K | exact |
| `hbm`, tuned Triton expert settings | 25.6 s | 46.7K | exact |
| `hbm`, NVFP4 n-gram table | 25.5 s | 46.8K | 0.011 / 0.103 |
| `hbm`, FP8 KV cache | 23.8 s | 50.1K | 0.013 / 0.112 |
| `hbm`, BF16 KV cache | 25.1 s | 47.6K | 0.012 / 0.119 |
| FlashInfer CUTLASS experts | 30.5 s | 39.1K | 0.010 / 0.093 |
| DeepGEMM experts | 25.1 s | 47.5K | 0.012 / 0.119 |
| `hbm`, gated norm, **grouped attention** | 21.5 s | 55.6K | 0.010 / 0.093 |
| **Stack**: the row above + `trim_last_layer` | 21.4 s | 55.9K | 0.009 / 0.093 |
| Stack with DeepGEMM experts | 20.5 s | 58.3K | 0.013 / 0.119 |

- **Sparse attention was the avoidable cost.** Below SM100 vLLM uses
  FlashInfer's generic kernel, one query row at a time, so each row reads and
  decodes its own ~2,048 keys. Our kernel
  ([`qsa_grouped.py`](../../../experiments/serving/gleipnir2_h100/qsa_grouped.py))
  takes 16 rows over the union of their blocks: 293 to 131 ms over the profiled
  prompts, with the stock kernel's error against FP32 (2.3e-3) on synthetic
  selections. It runs for one request with at least 1,024 new rows; anything
  else stays on the stock kernel.
- **vLLM's default expert settings are already best** at served lengths (540
  settings on one layer's real weights). The HPC backend does not support CUDA.
- **N-gram table.** On the GPU it saves 1.4% and cuts the KV cache from 3.34M to
  1.16M tokens. In NVFP4 (relative error 0.087) that is 2.13M at the same speed,
  with a score shift whose effect on detection is unknown.
- **What was left then:** experts 32% of GPU time, Gated DeltaNet 24%,
  hyper-connections 20%, sparse attention 20%. Prompts under about 4K tokens
  take at least 75 ms, because launching some 1,450 kernels one by one takes
  longer than running them.

## Version 2 image

The [image](../../../experiments/release_serving/gleipnir2/README.md) keeps the
n-gram table in host memory (user, 2026-12-30), unlike the runs above: scores are
equal to rounding, the 96 trajectories run at 62.9K prompt tokens/s instead of 64.1K,
and the prefix cache holds three times the tokens. A 1M-token prompt takes 26.8 s. A container is ready in 67 s,
from about 265 s, mostly because DeepGEMM's compiled kernels ship in the image.
Many sessions: [TraceLab replay](gleipnir2_tracelab.md).

# Serving the released monitors on an H100

Status: completed.
Date: 2026-12-08.

Question: how much faster than stock vLLM can the released Gleipnir 4B (v0.4)
and 27B (v0.2) serve on one H100 with the parts of the B200 stack that run on
Hopper, and at what quality and cost? Plan:
[H100 serving port](../../plans/h100_serving_port.md); runs, commands and
per-session receipts: [`h100_serving`](../../../experiments/serving/h100_serving/README.md).

## Setup

One Lambda `gpu_1x_h100_sxm5` (H100 80GB HBM3, 700 W, `$4.89/h`) with a
persistent filesystem for weights and compiler caches; vLLM 0.31.0, torch
2.13 (CUDA 13.0). Benchmark: the 96 agent trajectories (1,193,325 prompt
tokens), medians of three passes after warmup, one request at a time (c1, the
pricing basis) and 8 concurrent (c8).

- **Stock:** the documented stock vLLM BF16 recipe. vLLM chose FA3 attention
  and FlashInfer GDN prefill.
- **Fast:** stock plus FP8 on every large projection (attention qkv/o, MLP
  gate_up/down, GDN in_proj_qkvz/out_proj; vLLM online `fp8_per_channel`,
  per-channel weight and per-token activation scales, CUTLASS), the norm and
  activation quantization fusion passes, the lean GDN prefill host path,
  Gigatoken tokenization, CUDA graphs to 4,096 (4B) / 2,048 (27B) tokens and
  32,768-token chunks. Attention stays BF16 FA3. The 27B adds
  `--max-num-seqs 128` so vLLM's graph-memory profiling fits in 80 GB.
- **Fastkv:** fast plus FP8 attention (`--kv-cache-dtype fp8`, FA3 FP8 with an
  FP8 KV cache, unit scales).

Load receipts confirm every large projection ran FP8 (128 in the 4B, 256 in
the 27B; the small GDN gate projections stay BF16), the lean GDN path and its
zero-state branch ran, and tokenization went through Gigatoken with no
Transformers fallback.

## Speed

| Prompt tokens/s | 4B c1 | 4B c8 | 27B c1 | 27B c8 |
|---|---:|---:|---:|---:|
| Stock BF16 | 52,307 | 60,558 | 10,944 | 11,346 |
| Fast | **76,109** (×1.46) | **81,004** (×1.34) | **15,076** (×1.38) | **14,944** (×1.32) |
| Fastkv | 70,933 | 76,035 | 14,827 | 14,972 |

c1 p50 latency falls from 193 to 126 ms (4B) and from 906 to 623 ms (27B).
FP8 attention is slower than BF16 attention for the 4B (−6.8% c1) and no faster
for the 27B (−1.7% c1, +0.2% c8). The 4B penalty grows with prompt length (+1%
below 4K tokens, +5% at 4–16K, +7% above 16K), which points at FA3's FP8 kernel
at head dimension 256 rather than per-call overhead; this was not profiled.
The 27B barely gains from concurrency: one request already fills the GPU.

## Quality

pAUROC@20 against the recorded BF16 scores of the same rows
(`experiments.release_serving.stock_vllm`). For reference, stock vLLM BF16 on
the release run matched the recorded scores to MAE 0.004 (4B ID), 0.005 (4B
OOD) and 0.001 (27B ID), with pAUROC within 0.0006.

| Model, split | Fast | Recorded BF16 | Score MAE (max) | Correlation |
|---|---:|---:|---:|---:|
| 4B ID (3,012) | 0.9326 | 0.9332 | 0.011 (0.29) | 0.9985 |
| 4B OOD (6,395) | 0.8035 | 0.8039 | 0.014 (0.33) | 0.9974 |
| 27B ID (3,012) | 0.9419 | 0.9420 | 0.009 (0.10) | 0.9993 |

4B fastkv scored 0.9325 (ID) and 0.8035 (OOD), the same as fast. The 27B OOD
split and the 27B fastkv quality run were not measured: the user stopped the
27B run after ID because the 4B moved ID and OOD alike and by under 0.001.

FP8 projections keep ranking within the plan's 0.01 rule. Individual scores
move about three times as much as under BF16 for the 4B (seven times for the
27B, though with a smaller largest change), so rows near a fixed threshold can
flip.

## Cost

Cost per million prompt tokens at c1, against the released B200 stack
(204,673 and 50,788 tok/s at c1) at Runpod's on-demand `$8.99/h` on
2026-12-08:

| | H100 fast (`$4.89/h`) | B200 released (`$8.99/h`) | H100 / B200 |
|---|---:|---:|---:|
| 4B | $0.0178 | $0.0122 | 1.46× |
| 27B | $0.0901 | $0.0492 | 1.83× |

The B200 is 2.7× (4B) and 3.4× (27B) faster; the H100 is cheaper per token
only above a B200 rate of `$13.15/h` (4B) and `$16.47/h` (27B). The H100 fast
stack is cheaper per token than stock BF16 on a B200 at `$8.99/h` (103,266 and
21,720 tok/s), and the [release pricing decision](../../decisions/serving/price_release_models_on_the_released_stack.md)
keeps `$7.99/h` (user, 2026-12-08). The B200's lead comes from parts with no
Hopper path here: FP4 projections, Blackwell-only attention kernels and the
last-query final layer.

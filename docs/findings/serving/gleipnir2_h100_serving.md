# Gleipnir 2 35B on an H100 with stable vLLM

Status: completed.
Date: 2026-12-30.

One Lambda H100 SXM5, vLLM 0.36.0, block-FP8 experts, BF16 dense projections,
NVFP4 KV cache, seed 2. Commands and files:
[experiment](../../../experiments/serving/gleipnir2_h100/README.md).

**Result.** The model runs on one H100. With our patches it serves the 96 agent
trajectories (one text request at a time) at 55.3K prompt tokens/s against 43.8K
stock, about $0.0246 per million at $4.89/h. **Detection quality has not been
measured**: no ID or OOD run, canaries or retrievals, and no prompt above 32K.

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
- **What is left:** experts 32% of GPU time, Gated DeltaNet 24%,
  hyper-connections 20%, sparse attention 20%. Prompts under about 4K tokens
  take at least 75 ms, because launching some 1,450 kernels one by one takes
  longer than running them; longer CUDA graphs would need the grouped kernel to
  accept padded lengths first.

# Warm-start score drift in the 27B's FP8 path on an H100

Status: completed.
Date: 2026-12-10.

Question: why did baking the H100 compile caches into `gleipnir-serve:1.3-rc2`
change the 27B's scores, and which part of the stack is responsible? Runs
`h100rc03`–`h100rc20` and `h100race02`–`08` in [`release_serving`](../../../experiments/release_serving/README.md#next-image-h100-validation-frozen-2026-12-10-before-its-run);
results, logs and the experiment scripts (`h100race01/scripts`) are on the
Storage Box under `research/gleipnir/{results,logs/lambda}/release_serving/`.

## Answer

vLLM 0.31's CUTLASS FP8 GEMM (`CutlassFP8ScaledMMLinearKernel`) races on the
27B's MLP `gate_up_proj`. The server now disables that kernel, so every FP8
projection runs on torch's rowwise `_scaled_mm`
(`ChannelWiseTorchFP8ScaledMMLinearKernel`), which is deterministic across warm
starts, equally fast, and slightly closer to BF16. The FP8 KV cache is not
involved.

## First runs

The 27B served with vLLM's online FP8 projections (`--quantization online`,
`Fp8PtpcOnlineLinearMethod`: per-token activation quantization and CUTLASS
FP8 matmuls) returns run-to-run different scores when it starts with every
compile cache warm. Each smoke run scores a 198-token prompt and then a
200K-token one; the short score moved from the reference 0.542728 to values
between 0.504 and 0.571, and the long score moved by up to 0.046, differently
in each run. The cache contents are not at fault. A cold start
JIT-compiles vLLM's `_prepare_rope_positions_kernel` on the first request,
and that CPU stall lets the GPU drain; with Triton's and vLLM's caches both
warm nothing stalls, and the drift appears. `CUDA_LAUNCH_BLOCKING=1` removes
it with the full cache in place, so timing matters.

| Condition (27B unless stated, warm caches) | Runs exact |
| --- | --- |
| Cold start, or rc1 with at most the rope kernel warm (prefix caching) | 14 of 14 |
| rc2, prefix caching + `calibrated` (incl. one with vLLM's compile cache disabled) | 0 of 7 |
| rc2, no prefix caching | 3 of 4 |
| rc2, prefix caching + auto host tier | 1 of 1 |
| `CUDA_LAUNCH_BLOCKING=1` | 1 of 1 |
| Triton cache hidden or without the rope kernel (it compiles on first use) | 2 of 2 |
| vLLM's FCFS scheduler instead of `calibrated` | 1 of 2 |
| Lean GDN host path disabled (receipt: 0 lean calls) | 0 of 3 |
| V1 model runner (`VLLM_USE_V2_MODEL_RUNNER=0`) | 0 of 3 |
| BF16 KV cache (400K limit; own reference 0.521784) | 2 of 3 |
| `--no-async-scheduling` | 1 of 3 |
| FP8 fusion passes (`fuse_norm_quant`, `fuse_act_quant`) off | 1 of 4 |
| `--enforce-eager` (matches its own blocking reference) | 2 of 2 |
| **BF16 weights** (no online FP8, BF16 KV, 250K limit; cold + 4 warm) | **5 of 5** |
| 4B (BF16 on H100), prefix caching | 5 of 5 |

So the race needs the compiled FP8 online-quantization path; our scheduler,
the lean GDN path, the V2 runner, the FP8 KV cache, async scheduling and the
two FP8 fusion passes are each ruled out.

## Locating it

`h100race02`–`08` used rc2 at a 250K limit with an 8-prompt probe (distinct
prefixes, one repeat), comparing each warm start with a cold start that
compiled into the same cache volume. FP8 was applied to one projection group
at a time through the targets regex.

| Condition (27B, rc2, prefix caching) | Warm starts equal to cold |
| --- | --- |
| FP8 on attention qkv/o only | 3 of 3 |
| FP8 on GDN in_proj_qkvz/out_proj only | 3 of 3 |
| FP8 on MLP `down_proj` only | 3 of 3 |
| FP8 on MLP `gate_up_proj` only | 0 of 3 |
| All FP8 (the recipe) | 1 of 6 |
| All FP8, CUTLASS kernel disabled (torch rowwise) | 3 of 3 |

Drift hit individual requests (in one run the last prompt matched the cold
score while the first did not), and checksums of all 980 parameters and
buffers after load and after warmup were identical across runs, so the
weights and their online quantization are correct; the GEMM at run time is
not.

| Kernel (all FP8, warm) | 200K prefill | Mean \|Δ score\| vs BF16 weights, 7 prompts |
| --- | --- | --- |
| CUTLASS | 29.9 s | 0.030 (a cold run: 0.032) |
| torch rowwise | 29.6 s | 0.022 |
| BF16 weights | 34.5 s | — |

`gleipnir.serving.h100_server` now adds the CUTLASS kernel to
`VLLM_DISABLED_KERNELS`, and the H100 worker's receipt records each FP8
projection's kernel; `receipt_problems` rejects any other. With those sources
mounted into rc2 and the real `serve.py` (`h100race08`), vLLM recompiled
rather than reuse rc2's CUTLASS-era cache (66.5 s), all 256 FP8 projections
reported the torch kernel, and a fresh cache volume gave a cold start and five
warm starts with identical probe and smoke scores (smoke: short 0.518555,
200K 0.443329, extended 0.451253). Why CUTLASS races on this one shape is not
established; no upstream report matched.

## Consequences

- Images 1.2, `1.3-rc1` and `1.3-rc2` carry the race for the 27B on an H100;
  1.3 must be rebuilt with the fix and its caches recaptured. The smoke
  references for the 27B on H100 change with the kernel.
- The 4B on H100 (BF16 projections) showed no drift in any run.
- H100 27B quality numbers (the [H100 serving port](h100_serving_port.md)
  used CUTLASS with warm caches) need an ID parity rerun on the new kernel,
  and its serving benchmark a rerun, before the release cites them.
- The B200 stack (MXFP8, V1 runner) is a different path; its warm-cache
  identity checks have always matched exactly.

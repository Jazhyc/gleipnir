# Warm-start score drift in the 27B's FP8 path on an H100

Status: completed.
Date: 2026-12-10.

Question: why did baking the H100 compile caches into `gleipnir-serve:1.3-rc2`
change the 27B's scores, and which part of the stack is responsible? Runs
`h100rc03`–`h100rc20` in [`release_serving`](../../../experiments/release_serving/README.md#next-image-h100-validation-frozen-2026-12-10-before-its-run);
results, logs and the experiment scripts (`h100race01/scripts`) are on the
Storage Box under `research/gleipnir/{results,logs/lambda}/release_serving/`.

## Result

The 27B served with vLLM's online FP8 projections (`--quantization online`,
`Fp8PtpcOnlineLinearMethod`: per-token activation quantization and CUTLASS
FP8 matmuls) returns run-to-run different scores when it starts with every
compile cache warm. Each smoke run scores a 198-token prompt and then a
200K-token one; the short score moved from the reference 0.542728 to values
between 0.504 and 0.571, and the long score moved by up to 0.046, differently
in each run. The cache contents are not at fault. A cold start
JIT-compiles vLLM's `_prepare_rope_positions_kernel` on the first request,
and that CPU stall lets the GPU drain; with Triton's and vLLM's caches both
warm nothing stalls, and the drift appears. It is a host/device ordering race:
`CUDA_LAUNCH_BLOCKING=1` removes it with the full cache in place.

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
two FP8 fusion passes are each ruled out. The faulty kernel or buffer inside
vLLM's FP8 linear method is not yet identified.

## Consequences

- `gleipnir-serve:1.3-rc2` (baked H100 caches) is not shippable for the 27B.
  `1.3-rc1` and image 1.2 on an H100 carry the same latent race: a 27B
  container restarted with its caches warm can hit it.
- The 4B on H100 showed no drift in any run and can ship with baked caches.
- H100 27B quality numbers measured with warm compile caches (the
  [H100 serving port](h100_serving_port.md) ran from caches on the
  `gleipnir-h100` filesystem) should be rechecked once the cause is fixed;
  whether the drift reaches requests after the first few is unmeasured.
- The B200 stack (MXFP8, V1 runner) is a different path; its warm-cache
  identity checks have always matched exactly.
- Open: find the racing read in vLLM 0.31's FP8 online linear method (per-token
  quantization scratch buffers and CUTLASS workspace are the first suspects),
  fix or work around it, then rerun the warm-start repeats above.

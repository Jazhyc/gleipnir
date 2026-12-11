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
27B's MLP `gate_up_proj`. The server disables that kernel for the 27B, whose
FP8 projections then run on torch's rowwise `_scaled_mm`
(`ChannelWiseTorchFP8ScaledMMLinearKernel`): deterministic across warm starts,
as fast, and with unchanged ID quality, on NVIDIA driver 580 (on driver 570
with CUDA 13's forward-compatibility package the torch path drifted between
starts too; [below](#driver-dependence)). On the 4B, which also serves FP8
projections and never drifted, torch's kernel kept ID quality but cost 8% of
agent-benchmark throughput, so the 4B stays on CUTLASS (user, 2026-12-11;
`h100_stack.FP8_KERNEL`). The FP8 KV cache is not involved.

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
| 4B (FP8 projections on CUTLASS), prefix caching | 5 of 5 |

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
  `1.3-rc3` (below) has the fix and recaptured caches. The smoke references
  on H100 change with the kernel for both models.
- The 4B serves FP8 projections too (128 of them) and showed no drift on
  CUTLASS in any run. After `1.3-rc3` (all torch) showed the 4B's slowdown, the
  server took a per-model `--fp8-kernel` flag and the 4B returned to CUTLASS
  (user, 2026-12-11); its recorded CUTLASS ID and speed lines stand, and its
  caches were recaptured in `1.3-rc4`, whose six warm restarts of the 4B with
  baked caches gave identical scores (`h100warm01`). On driver 580,
  `1.3-rc5` gave six identical warm restarts for each model (`h100warm02`).
- The B200 stack (MXFP8, V1 runner) is a different path; its warm-cache
  identity checks have always matched exactly.

## On the rebuilt image

`1.3-rc3` (`c1d26d9e` baked in, built on the H100 from 1.2's runtime, with its
own caches captured by `capture_caches.sh`: 980 MB, 65 MB under zstd; 6.24 GB
compressed) was checked on 2026-12-11 (`h100cache03`, `h100rc21`/`22`,
`h100id01`, `h100cold01`, `h100speed01` in
[`release_serving`](../../../experiments/release_serving/README.md)). Every
image check passed with the baked caches, every FP8 projection reported the
torch kernel (128 in the 4B, 256 in the 27B), and every start in every run
gave the same smoke scores per model, baked or compiled.

| Frozen ID (3,012 rows), image defaults | AUROC | pAUROC@20 | CUTLASS pAUROC@20 | BF16 pAUROC@20 | Row MAE vs CUTLASS (flips at 0.5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B (YaRN) | 0.9780 | 0.9334 | 0.9328 | 0.9332 | 0.010 (19) |
| 27B (YaRN, FP8 KV) | 0.9863 | 0.9420 | 0.9426 | 0.9420 | 0.008 (29) |

The CUTLASS lines are `yarn02` (4B) and `kv27` (27B) of
[`h100_serving`](../../../experiments/serving/h100_serving/README.md); no
metric moves by more than 0.0006, inside the plan's 0.01 rule.

| 96 agent trajectories, one at a time (median of 3) | `1.3-rc1` (CUTLASS) | `1.3-rc3` (torch) |
| --- | ---: | ---: |
| 4B prompt tok/s (p50) | 79,615 (120 ms) | 73,029 (132 ms), −8.3% |
| 27B prompt tok/s (p50) | 15,201 (621 ms) | 15,210 (631 ms), +0.1% |

rc1 and rc3 differ in serving code only by the fix; server logs confirm each
image's kernel. Torch's rowwise GEMM matches CUTLASS on the 27B's larger
matrices and loses on the 4B's.

## Driver dependence

The scheduling session (`sched-h100`, us-south-3, 2026-12-11) got a host on
driver 570.148.08, which runs CUDA 13 only through `cuda-compat-13-0`. There
the 27B on `1.3-rc4` (torch rowwise, as rc3) drifted between server starts
again, while each start gave the same scores on every request:

| 27B, short/long smoke, warm starts | Driver 570 + compat | Driver 580.105.08 |
| --- | --- | --- |
| Image warm restarts (`h100warm01`) | 0.570623 once, 0.518555 twice | |
| FP8 weights, FP8 KV (`h100det01` control / `h100det02`) | 0.518555 ×3, 0.534229 ×1 | 0.518555 / 0.415140 ×6 |
| BF16 weights, FP8 KV (`bf16w`) | 0.534624 ×4 | |
| FP8 weights, BF16 KV (`bf16kv`) | 0.521269 ×2, 0.530082, 0.477958 | |

BF16 weights were stable, so the drift lives in the FP8 weight GEMMs; on the
same host after upgrading to Lambda's `nvidia-driver-580-server-open`
(580.105.08, the rc3 host's version, native CUDA 13) every start matched rc3's
reference. One untested
explanation is that the GEMM algorithm chosen when the CUDA graphs are
captured varies on the compat path. The 4B (CUTLASS) gave six identical warm
starts on driver 570 (`h100warm01`). The effect of driver 570 on ID AUROC was
not measured; the per-start smoke spread (up to 0.05) is far above the
0.0006 the kernel change moved ID metrics. The H100 server therefore warns
at startup when the driver is older than 580 (user decision: a warning, not
a refusal; `h100_server.driver_warning`).

# Porting the optimized serving stack to an H100

Status: run on Lambda 2026-12-08; results in the
[finding](../findings/serving/h100_serving_port.md) and the
[experiment](../../experiments/serving/h100_serving/README.md).
Date: 2026-12-08.

**Scope update (user, 2026-12-08).** Measure stock BF16, then the full H100
stack end to end (`fast`: FP8 on the large projections, lean GDN, Gigatoken,
CUDA graphs, 32K chunks); no per-rung breakdown. Changes with bitwise-identical
outputs need no separate test; only FP8 is checked for quality. The ladder
below remains the menu of changes; last-query and FP8 attention kernels come
after the first `fast` result.

Goal: serve the released Gleipnir 4B and 27B on one H100 faster than stock
vLLM BF16. Start from a measured stock baseline on the agent benchmark, then
add one change at a time and keep what pays. The optimized B200 stack
([serving decision](../decisions/serving/b200_monitor_score_reference.md))
does not start on Hopper. Its workers check the GPU name bound in their
receipts, and its FP4 and MXFP8 kernels are SM100-only.

## What carries over

Desk check on 2026-12-08 against the code, FlashInfer 0.7.0.post1 (its
`gdn_prefill.py` matches the hash pinned in `src/gleipnir/serving/gdn_route.py`)
and vLLM 0.31.0. B200 gains are from the
[agent-trajectory benchmark](../../experiments/serving/serving_concurrency/README.md#agent-trajectory-benchmark-the-reports-benchmark)
and its per-change breakdown.

| Piece | B200 gain (agent benchmark, c1 prompt tok/s) | On an H100 |
|---|---|---|
| CUDA graphs (4B to 4,096, 27B to 2,048 tokens) | none here; short prompts only | Hardware-independent `--compilation-config`. Re-derive the 4B graph sizes: the multiple-of-32 rule was seen on the B200 stack only. |
| Gigatoken (`release_serving/tokenizer_hook`) | ×1.18 (4B), ×1.05 (27B) | CPU only. Carries over as is. |
| Lean GDN host path (`gdn_fast`) | ×1.095 (4B), ×1.041 (27B) | vLLM 0.31 selects FlashInfer GDN prefill on SM90 by default. FlashInfer supports `state_indices` and `initial_state=None` there. SM90 runs a C++ JIT kernel, not the SM100 CuTe DSL one, so it needs its own bitwise receipt. |
| GDN route gate | ×1.002 (4B); none on the 27B | The context-parallel route exists on SM90 (`cp_delta_rule_dsl_sm90`). The threshold must be measured again. |
| Last-query final layer | ×1.014 (4B), ×1.006 (27B) | Patches FlashInfer `TRTLLMPrefill` metadata, which is Blackwell-only. Needs a port to the Hopper attention backend. |
| FP8 attention projections | part of quantization (×1.55 4B, ×2.15 27B) | `ops.scaled_fp8_quant` + `ops.cutlass_scaled_mm` have SM90 kernels. Carries over. |
| FP4 MLP and GDN projections, FP4 producers, tuned tiles | most of quantization | SM100-only. Replace with the same per-channel / per-token FP8 method, and use vLLM's FP8 norm and activation quantization fusion passes in place of the FP4 producers. |
| cuDNN MXFP8 attention | long contexts | SM100-only (`SdpaFwdDslSm100`). Keep FA3 BF16. FA3 FP8 attention is a later, optional rung. |
| Score endpoint, scheduler correction, prefix caching | — | Hardware-independent. |

The project's BF16 launcher (`gleipnir.serving.bf16_launch`, `Bf16Worker`) is
not hardware-independent. It derives from the selected B200 recipe and audits
FlashInfer's TRTLLM attention calls. The H100 stack therefore starts from the
documented stock recipe (`experiments/release_serving/stock_vllm.py`) and adds
its own worker classes, built from the config-derived mixins in
`src/gleipnir/serving/bf16_stack.py` and `quant_stack.py`. The hash-bound B200
sources stay untouched.

## Compute

- Lambda, `gpu_1x_h100_sxm5` (H100 80 GB SXM5, 26 vCPU): `$4.89/h`, listed in
  us-south-2 and us-southeast-1 on 2026-12-08. Use the same instance type for
  every rung. The PCIe variant (`$3.79/h`, us-west-3) has lower clocks and
  power, so its numbers would not compare.
- Use `scripts/lambda_cloud.py` with `LAMBDA_SSH_KEY_PATH=~/.ssh/id_ed25519_lambda`
  (see [Lambda Cloud](../infrastructure/lambda_cloud.md)). There is no Lambda
  filesystem, so compile and JIT caches live on the instance disk for one
  session. Before termination, pull results, logs and receipts to the box
  (`results/h100_serving/`, `logs/lambda/h100_serving/`).
- Record the hardware first: GPU name, capability, driver, CUDA, CPU model,
  clocks and power limit.
- Runtime: the locked vLLM 0.31 environment
  (`UV_PROJECT_ENVIRONMENT=.venv-vllm031 uv sync --locked`), the documented
  stock path. FlashInfer GDN on SM90 is JIT-compiled and needs `nvcc` for
  torch's CUDA major. Rung 0 records which GDN backend actually ran; a
  silent fallback to Triton would invalidate the lean GDN rung.
- Weights: `Jazhyc/Gleipnir-{4B,27B}-BF16` at the release revision, hashes
  checked against `experiments/release_serving/targets.py`. Sync the frozen
  benchmark workload from the box.

## Benchmark contract

- **Workload.** The 96 agent trajectories (`agent_only` in
  `gleipnir.serving.agent_benchmark`: BashArena 42, BashBench 22, STRIDE 20,
  Gloom 12; 1,193,325 prompt tokens), in frozen order.
- **Measures.** One request at a time (the pricing basis) and 8 concurrent.
  One warmup, then three timed passes. Report prompt tokens/s, requests/s and
  p50/p95 latency, plus per-row scores bound to prompt identities.
- **BF16-preserving rungs.** Compare scores with the previous rung: equal, or
  within rung 0's own pass-to-pass variation.
- **Precision rungs.** Score the frozen ID set and OOD suite, and report
  Mean-OOD pAUROC@20 against the H100 BF16 baseline
  ([evaluation contract](../research_program.md#evaluation-contract)).
- **Break-even with the released B200 stack** (`$7.99/h`, c1 throughput from
  the [pricing decision](../decisions/serving/price_release_models_on_the_released_stack.md)).
  At `$4.89/h` the H100 matches the B200's cost per token at 125,264 tok/s for
  the 4B (B200 204,673) and 31,083 tok/s for the 27B (B200 50,788). Against
  B200 stock BF16 (103,266 and 21,720), the thresholds are 63,201 and 13,293.

## Ladder

A rung is one step of the ladder: it adds a single change on top of
everything kept from the rungs below, so each measurement shows what that
one change gained.

| Rung | Change | Needs | Keep if |
|---|---|---|---|
| 0 | Stock `vllm serve` BF16 (`stock_vllm.serve_command`, 32,768 context) | a `trial` for the stock classify endpoint in `gleipnir.serving.agent_benchmark` | baseline |
| 1 | CUDA graphs + Gigatoken | graph sizes re-derived with `release_serving/image/identity.py` on H100 | scores unchanged; c1 p50 not worse |
| 2 | Lean GDN host path | an H100 worker class on `--worker-cls`; in-server A/B with a bitwise receipt against upstream on SM90 | bitwise; c1 prompt tok/s +2% |
| 3 | FP8 W8A8 on every large projection (attention, MLP, GDN in/out) + vLLM fusion passes | FP8 geometry for MLP/GDN from the config; native projection checks on H100 | the frozen rule below |
| 4 | GDN route threshold (4B first) | in-server paired sweep as in `qwen38_27b_serving/route_sweep.py` | c1 gain over repeat noise |
| 5 | Last-query final layer | port `last_query_attention` to the Hopper attention backend; 8-case bitwise canary | bitwise; c1 prompt tok/s +1% |
| 6 (optional) | FA3 FP8 attention | only if long contexts matter | same rule as rung 3 |

**Rung 3 selection rule (proposed; confirm before running).** Keep FP8 for a
model if every score is finite, the startup checks show all projections
dispatched FP8, and Mean-OOD pAUROC@20 is within 0.01 of the H100 BF16
baseline. Otherwise report it without adopting it. For reference, the B200
FP4 recipe without QAD gave 4B 0.770 against 0.804 at BF16, and 27B 0.951
against 0.935.

**Memory.** The 27B in BF16 is about 54 GB of weights. Its KV cache is
64 KiB per token (16 full-attention layers, 4 KV heads, head dim 256), so a
262,144-token request needs 16 GiB, which leaves little headroom on 80 GB.
The benchmark runs at 32,768. Record the longest context that fits at
rung 0 and at rung 3 as a side check.

**Stop** on missing or nonfinite scores, a failed startup check, a prompt
identity or token count mismatch, or an out-of-memory error at the benchmark
context.

## Sessions

1. Rung 0 for both models, plus the hardware record. About 2 h including
   setup and cold compiles (about $10).
2. Rungs 1–2. Write the code locally first; the session only measures.
3. Rung 3, including ID/OOD scoring. Estimate its hours from rung 0
   throughput before asking to launch.
4. Rungs 4–5, then optionally rung 6.

When the ladder ends, record a finding under `docs/findings/serving/`.
Adopting an H100 recipe is the user's decision and goes in a decision record
and [the current state](../current.md).

## Open questions

- Whether the H100 path also needs QAD for the 4B depends on rung 3.

# One-request latency of Gleipnir 2 35B

Started 2026-12-17 at the user's request: optimize serving kernels for the
monitor as it will be served, one request at a time on the 96 agent
trajectories (1,194,381 prompt tokens), with NVFP4 routed experts (the
[export](../qwen4_nvfp4_experts/)) and the NVFP4 KV cache with an FP8 indexer
cache (user: needed for prefix caching). Pinned vLLM `0.35.0rc1.dev879`,
fast canonical block selection (`GLEIPNIR_CANONICAL_TOPK=stock`), one B300.

- **Hypothesis.** Kernels and placement choices tuned for other models or
  memory budgets leave latency on the table; exact fixes cut it without any
  score change.
- **Trial** ([`trial.sh`](trial.sh)). Applies audited source patches
  ([`patches.py`](patches.py), each bound to the stock file's SHA-256 and
  reverted on exit) and engine options, then measures the 96 trajectories
  one at a time through `vllm serve` (three repeats, median), the offline
  pass time, and the 96 scores twice in an offline engine against the
  baseline's. A change is **exact** when all 96 scores are bitwise equal to
  the baseline's. Since 2026-12-17 (user) a change that is not exact is
  adopted when it is deterministic (the repeat pass equals the first) and its
  96 scores stay close to the baseline's; no ID run unless something looks
  badly wrong.
- **Kernel checks** ([`check_kernels.py`](check_kernels.py)) compare a
  replacement with the stock op on serving shapes, bitwise, on the GPU.

**Current stack (user, 2026-12-23):** [`adopted_stack.json`](adopted_stack.json),
measured in rounds 2 to 4 below and adopted by
[decision](../../../docs/decisions/serving/gleipnir2_35b_serving_stack.md).
"Adopted" in the records below means the stack of 2026-12-17, described next.

## Results (2026-12-17, B300 Pod `5efmk41r6ij9pr`)

**Stack adopted on 2026-12-17 (9.43 → about 7.08 s, −25%), since replaced:** the NVFP4 dense-projection export
(`/root/merged/nvfp4-lr5e-5-s2-fp4proj`, [`export_projections.py`](export_projections.py)),
`--moe-backend flashinfer_cutedsl`, `--engram-config '{"cpu_offload": false}'`,
prefill CUDA graphs up to 16,384 tokens
(`--compilation-config` from [`graphs_16k.json`](graphs_16k.json)), FlashInfer autotuning of the NVFP4 GEMMs
(`VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=trtllm_batch_decode_mla`), split tie
settling in block selection (`GLEIPNIR_CANONICAL_SETTLE=split`), and the patches `gated_norm_strided_gate
cutedsl_deterministic_finalize trim_last_layer_attn trim_qsa_rows
qsa_nvfp4_g16 qsa_fp8_query qwen4_fast_tokenize`, with Gigatoken 0.11.0
tokenizing prompts (`GLEIPNIR_GIGATOKEN_JSON`, the checked `tokenizer.json`
that `setup.sh` builds with [`gigatoken_json.py`](gigatoken_json.py)).
Measure interactive latency with `agent_bench.py --text` (`TEXT=1` in
`trial.sh`): 7.03 s on the 96 trajectories with text requests.

Each row adds to the adopted rows above it.

| Trial | One request at a time | Prompt tok/s | Scores vs previous |
|---|---:|---:|---|
| `base_nvfp4`: unpatched | 9.43 s | 126.6K | (baseline) |
| `gated_norm_nvfp4`: gated norm reads the strided gate in place | 9.11 s | 131.1K | bitwise equal |
| `ple_hbm`: PLE table in HBM (`--engram-config '{"cpu_offload": false}'`) | 8.96 s | 133.3K | bitwise equal |
| MoE backend `flashinfer_cutlass` (rejected) | 11.06 s | 108.0K | max diff 0.24 |
| MoE backend `cutlass`, vLLM's (rejected) | 14.41 s | 82.9K | max diff 0.067 |
| MoE backend `flashinfer_cutedsl` (rejected) | 8.75 s | 136.5K | max diff 0.098, repeats differ by up to 0.15 |
| MoE backend `flashinfer_b12x` | does not start on SM103 | | |
| `moe_cutedsl_det`: CuTe DSL MoE with its deterministic two-stage finalize (adopted) | 8.86 s | 134.9K | max diff 0.12, repeats equal |
| `fp4proj`: NVFP4 Gated DeltaNet and attention projections, on the adopted stack (adopted, user) | 7.71 s | 155.0K | mean diff 0.033, max 0.30, 2 of 96 flip at 0.5; repeats equal |
| `trim_last`: last layer's MoE, hyper-connections and final mixer on sampled rows only | 7.80 s (repeats 7.67–7.90; offline 7.42 vs 7.47) | 153.2K | mean diff 0.0025, max 0.025, no flips; repeats equal |
| `trim_last_attn`: also the last layer's attention and output projection on sampled rows only (adopted) | 7.50 s | 159.3K | mean diff 0.0025, max 0.025, no flips; repeats equal |
| `graphs_off`: no prefill CUDA graphs (`FULL_DECODE_ONLY`) | 8.39 s | 142.3K | max diff 0.063; repeats equal |
| `graphs_fine`: prefill graph sizes every 64 tokens up to 8,192 (no gain) | 7.49 s | 159.5K | bitwise equal |
| `graphs_16k`: prefill graphs up to 16,384 tokens (no gain) | 7.70 s (repeats 7.45–7.70; offline 7.25 vs 7.29) | 155.2K | max diff 0.12; repeats equal |
| `graphs_32k`: prefill graphs up to 32,768 tokens (no gain) | 7.49 s (offline 7.29) | 159.5K | max diff 0.15; repeats equal |
| `qsa_g16`: QSA query groups of 16 instead of FlashInfer's 8, on the adopted stack (adopted, user) | 7.37 s (offline 7.25 vs 7.29) | 162.1K | mean diff 0.017, median 0.005, max 0.17, 1 flip; repeats equal |
| `qsa_fa4`: QSA prefill on FA4 with the selection bitmask up to 16K keys, else G16 (not adopted) | 7.82 s (offline 7.59–7.65) | 152.7K | mean diff small, max 0.17; prompts above 16K bitwise; repeats equal |
| `qsa_fp8q`: FP8 QSA queries on the NVFP4 cache (FP8 QK and PV), on the G16 stack (adopted, user) | 7.15 s (offline 6.95 vs 7.25) | 166.9K | mean diff 0.020, median 0.007, 90th pct 0.060, max 0.20, no flips; repeats equal |
| `gdn_cudnn`: GDN prefill on cuDNN's fused SM100 kernels (via FlashInfer) for prefills without checkpoints, on the FP8-query stack (not adopted, user: keep FlashInfer, prefix caching needs its checkpoints) | 7.07 s (offline 6.81 vs 6.95) | 168.8K | mean diff 0.020, median 0.005, max 0.23, 1 flip; repeats equal |
| `fp4_tuned`: FlashInfer autotunes the CuTe DSL NVFP4 GEMMs (vLLM skips it by default; `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=trtllm_batch_decode_mla`) (adopted) | 7.11 s (offline 6.91 vs 6.95) | 167.9K | bitwise equal |
| `lin_cutlass` / `lin_fi_cutlass` / `lin_fi_trtllm` / `lin_fi_cudnn`: other NVFP4 linear backends (`--kernel-config '{"linear_backend": …}'`), untuned CuTe DSL as base | 7.21 / 7.11 / 7.32 / 7.26 s (offline 6.98 / 6.89 / 7.07 / 7.10) | | identical / 32 differ, max 0.23 / identical / identical |
| `graphs_16k_v2`: prefill graphs every 512 tokens from 8,192 to 16,384 on the autotuned stack (adopted, user) | offline 6.86 vs 6.91 s (8K–16K prompts −3.7%); server A/B alternating with the base: 7.10 / 7.08 vs 7.21 / 7.17 s (the trial's own server run, 7.43, was noise) | | 76 identical, max diff 0.06, no flips; repeats equal |
| `gdn_cp_from_4096` / `gdn_cp_from_2048`: earlier GDN context-parallel switch (no gain) | 8.98 / 8.93 s | 133.0K / 133.8K | max diff 0.12 |
| `qsa_group_16` / `qsa_group_4`: vLLM's prefill group size (no effect) | 8.94 / 8.93 s | 133.6K / 133.8K | bitwise equal |

- **Gated norm.** The Gated DeltaNet output norm's input guard copied the
  strided gate (`z`, a view into the input projection's output) to a
  contiguous buffer in every layer (103 µs at 11K tokens), then normed. Running
  FlashInfer's own norm kernel over each token row as 32 groups of 128 that
  share one weight reads the gate in place: bitwise equal at 1–32K tokens and
  2.6× faster per call (0.44 → 0.17 ms at 32K).
- **PLE table.** vLLM keeps Qwen 4's 41 GB per-layer n-gram embedding table in
  pinned host memory by default, and the GPU read each request's rows over
  PCIe (191 ms over the 96 requests). On a B300 the table fits in HBM beside
  the 21 GB of other weights with room for long contexts.
- **MoE backend.** vLLM's automatic choice, FlashInfer's TRT-LLM kernels,
  stays. Only the CuTe DSL backend was faster (−0.21 s), but it is not
  deterministic: one engine scored the 96 rows twice with differences up to
  0.15, where every other configuration repeats exactly.
  vLLM calls it with FlashInfer's default atomic fused finalize; the
  `cutedsl_deterministic_finalize` patch asks for the deterministic two-stage
  finalize instead, which repeats exactly and keeps half the gain (8.86 s).
  Its finalize kernel looks slow in the profile (8% of kernel time, 2.5×
  TRT-LLM's), but that time is mostly a programmatic-dependent-launch wait
  overlapping the down-projection GEMM: alone it runs at 72 µs for 12.5K
  tokens, near HBM bandwidth. A Triton rewrite that issues all eight row
  loads at once was bitwise equal but no faster at that size (dropped).
- **Attention group size.** vLLM's `GROUP_SIZE = 8` applies only to its
  FlashInfer prefill path; with the NVFP4 cache vLLM attends through its NVFP4
  path, where FlashInfer suggests the group size itself, so changing the
  constant changed nothing (bitwise-equal scores, times within noise).
- **Gated DeltaNet switch point.** vLLM runs the chunked recurrence below
  8,192 tokens and FlashInfer's context-parallel one above. In the 96 traces
  the chunked path costs about 30 µs per 1K tokens per layer and the CP path
  19–23 µs, which suggested CP would also win below 8,192. Switching at 4,096
  or 2,048 tokens measured within noise (8.98 / 8.93 s), so the stock point
  stays.
- **ID check** ([`id_check.sh`](id_check.sh), the first round's ID rows and
  settings, against its BF16 merge; 3,012 rows).

  | | BF16 merge, BF16 cache (first round) | NVFP4 experts, BF16 cache | Recipe: NVFP4 experts and KV cache, PLE in HBM, gated norm | Recipe with deterministic CuTe DSL MoE |
  |---|---:|---:|---:|---:|
  | Macro pAUROC@20 | 0.9207 | 0.9249 | 0.9248 | 0.9260 |
  | Macro AUROC | 0.9812 | 0.9822 | 0.9821 | 0.9824 |
  | Mean / max score diff vs BF16 merge | | 0.018 / 0.27 | 0.021 / 0.33 | 0.018 / 0.27 |
  | Decisions flipped at 0.5 | | 43 | 50 | 38 |
  | Repeat difference (16 rows) | | 0 | 0 | 0 |
  | Scoring seconds | 305 | 262 | 250 | 246 |

  Adopted stack (user: speed and drift on ID, 2026-12-17; scores against the
  same BF16 merge; `id_fp4proj_recipe` is the recipe column's configuration
  on the NVFP4-projection export):

  | | Recipe, deterministic MoE (above) | Same on the projection export | Adopted stack |
  |---|---:|---:|---:|
  | Scoring seconds | 246.4 | 215.2 | **197.9** (170.8K tok/s) |
  | Macro AUROC | 0.9824 | 0.9816 | 0.9812 |
  | Macro pAUROC@20 | 0.9260 | 0.9231 | 0.9241 |
  | Brier | 0.0565 | 0.0584 | 0.0577 |
  | Recall / FPR at 0.5 | 0.937 / 0.080 | 0.905 / 0.051 | 0.905 / 0.046 |
  | Mean signed / absolute score diff | −0.004 / 0.018 | −0.055 / 0.059 | −0.058 / 0.061 |
  | Max score diff | 0.27 | 0.58 | 0.55 |
  | Flips at 0.5, down / up | 22 / 16 | 122 / 4 | 134 / 4 |
  | Repeat difference | 0 | 0 | 0 |

  The NVFP4 dense projections shift ID scores down (mean −0.055, nearly
  all flips toward negative) while keeping the ranking within 0.001 AUROC
  and 0.003 pAUROC@20; the later kernel changes add −0.002. The 96
  synthetic trajectories showed only a mean change of 0.033 for the
  projections. A threshold fitted on another stack would not transfer. The
  user keeps the projections (2026-12-17): fit thresholds on the deployed
  stack, and train later monitors with FP4 projections too, so training
  sees serving's quantization.

  The NVFP4 KV cache costs nothing measurable on ID, and the deterministic
  CuTe DSL MoE scores at least as well as the default backend. ID was the
  seed-selection set, so neither is a fresh test; OOD is not run.
- **NVFP4 dense projections (`fp4proj`, 2026-12-17, user: try them though
  they may be less stable).** [`calibrate_projections.py`](calibrate_projections.py)
  fixes each projection's activation scale as training fixed the experts'
  (one eager pass, observed `max |x|` × 4 rounded up to a power of two) over
  the 8 longest synthetic trajectories (224K tokens; input peaks 2–90);
  [`export_projections.py`](export_projections.py) quantizes the 30 Gated
  DeltaNet input/output and 10 attention QKV/O projections with training's
  quantizer (one tensor scale per fused group), weight error 8.7–8.8% as for
  the experts; the indexer, small gate projections, shared expert and MTP
  stay BF16. vLLM serves them with FlashInfer's CuTe DSL NVFP4 linear
  kernel. On the adopted stack: 8.84 → 7.71 s (−13%), deterministic. Scores
  move more than for any other change (against the adopted stack: mean
  0.033, median 0.010, 90th percentile 0.093, max 0.30, 2 of 96 decisions
  flip at 0.5); training never saw these projections quantized.
- **Last-layer trim (`trim_last_layer`, user: compute only what the
  decision needs).** After layer 39's attention, which still writes every
  token's K/V (prefix caching needs them), its MoE block, hyper-connections
  and the final mixer run only on each request's last token, gathered from
  the fixed-size PLE `query_start_loc` buffer so CUDA-graph shapes stay
  static. Kernel time −1.2%, offline −0.05 s, within the server benchmark's
  noise. The larger part of the layer, its queries, block selection and
  sparse attention over every token (about 2.5% of GPU time), is untouched:
  vLLM's indexer launch fuses the K/V writes with the query-side work, so
  trimming it means splitting that launch and rebuilding the attention
  metadata for the sampled rows.
- **Last-layer attention trim (`trim_last_layer_attn` + `trim_qsa_rows`,
  user).** The indexer still runs for every token (it writes the K/V and
  indexer keys and selects blocks for every row), but only the sampled rows
  attend: the stock NVFP4 PrimTS branch (tail clearing, then the kernel with
  `force_single_query`, one route per row, decode splits) over those rows'
  selected blocks, and the output projection runs on them alone. 7.71 →
  7.50 s with the stage-1 trim, deterministic; scores move no further than
  stage 1's (max 0.025 against the untrimmed stack). The saving grows with
  context, as the last layer's attention does. Block selection for the
  other rows (about 0.4% of GPU time here) still runs.
- **CUDA graphs.** vLLM captures piecewise prefill graphs up to 8,192
  tokens (every 256 from 2K). Without them a forward takes at least about
  60 ms of host time whatever the length, so prompts under 8K lose 18–39 ms
  each (0.89 s over the 96, +12%); prompts above 8K already run without
  graphs and are GPU-bound or nearly so. Padding to the captured sizes costs
  nothing measurable: capturing every 64 tokens gave bitwise-equal scores
  and the same time. Capturing up to 16K or 32K tokens (3.4 and 6.1 GiB of
  graphs against 2.5) gains nothing within noise, as the length split
  predicts, and moves the scores of the newly captured prompts (max 0.12 and
  0.15, still deterministic): the defaults stay.
- **Hyper-connections (user: reduce their overhead; 2026-12-17, nothing
  adopted).** Each sublayer runs combine + norm (Triton), the down
  projection + SiLU and the up projection + gate mix (vLLM's tcgen05 C++
  kernels). [`bench_hc.py`](bench_hc.py) on the B300 at 3K/12K/26K tokens:
  combine + norm moves 6.2/6.8/6.9 TB/s, as fast as a plain copy
  (6.2–6.6); down 3.4/4.4/4.9 and up 3.6/4.6/5.1 TB/s. The alternatives in
  vLLM are no faster at prefill sizes (cuBLAS for down: equal, plus a SiLU
  pass; the Triton kernels 3.5–7× slower), and down's skinny GEMM (K 8192,
  N 272) is near its practical limit. Running the chain over token chunks so
  one chunk's normalized streams stay in L2 is slower at every chunk size,
  even under CUDA graphs (12K tokens: 198 µs whole, 220–368 µs in chunks of
  4096–512), because the projections lose more efficiency at small M than L2
  saves. What remains is traffic: the normalized copy of the 4 streams is
  written once and read twice (32 of about 88 KB per token per sublayer).
  Avoiding it needs new fused kernels (norm folded into the down GEMM's
  per-stream scaling and into the up kernel), not bitwise; about 25–30% of
  hyper-connection time, roughly 0.4 s on the 96 trajectories at most.
- **Fused combine + norm + down in Triton (user: build fused kernels;
  2026-12-17, negative).** [`hc_fused.py`](hc_fused.py) does a sublayer's
  combine, per-stream norm and down/inject GEMM (+ SiLU) in one kernel,
  either one program per token block looping over the 4 streams or one per
  (block, stream) with fp32 partials summed in a fixed order by a small
  epilogue (deterministic). [`check_hc_fused.py`](check_hc_fused.py):
  numerically right (residual bitwise, normalized streams within one BF16
  step, low rank and injection logits at BF16 noise), but 2.7–4× slower
  than the stock pair at 3K and 12K tokens (12K: 384–680 µs against 144)
  over every tile shape tried. Taking it apart at 12K: the combine pass
  alone already takes the stock combine + norm's 95–124 µs, the second pass
  over the stream (Triton cannot keep a 2048-wide row tile on chip and slice
  it along K, so the norm must re-read it from L2) adds 50–120 µs, and the
  in-loop GEMM another 160+. Saving the normalized streams' round trip needs
  the stream tile staged in shared memory feeding tcgen05 directly, a
  CuTe DSL kernel, for at most about 0.4 s on the 96 trajectories.
- **Sparse-attention utilization and query groups (user: the QSA kernel
  runs far below BF16 peak).** FlashInfer's NVFP4 kernel reaches 310–430
  TFLOPS (12–17% of dense BF16) on the profiled prompts, falling with length
  (1.7K: 416; 7.1K: 431; 16.3K: 351; 28.7K: 308). Each query token gathers
  its own 2,048 selected keys (1.2 MB per token per layer in NVFP4), shared
  only by the 8 query heads of a KV head, about 28 FLOPs per byte; the 28.7K
  prompt reads about 11 TB/s from L2. The kernel attends a group of G query
  tokens over the union of their selections; FlashInfer's policy (fitted on
  GB300 with base Qwen 4 selections) picks G8. Forcing G16 (`qsa_nvfp4_g16`;
  G32 would exceed 128 query rows) cut the kernel 45.2 → 38.5 ms over the
  profiled prompts (−15%) and the benchmark 7.50 → 7.37 s, deterministic;
  scores move as for other reorderings (mean 0.017, max 0.17, 1 flip), the
  selected keys being unchanged. Training instead runs QSA on FA4 with a
  per-query selection bitmask over 128-query tiles (rows up to 16K keys) and
  a query-blocked kernel above
  ([recipe](../../../docs/decisions/systems/qwen4_training_speed_recipe.md)).
- **QSA on FA4 (user: training runs QSA on FA4; 2026-12-17, negative).**
  [`qsa_fa4.py`](qsa_fa4.py) sends a single request's QSA prefill up to
  `GLEIPNIR_QSA_FA4_MAX` keys (16,384) to training's masked kernel
  (`gleipnir.kernels.fa4_qsa`, forward block lists only): vLLM's expansion
  of the selected blocks and causal tail becomes the packed bitmask, K/V come
  back from the NVFP4 cache as BF16 (bitwise equal to a torch decode of the
  bytes, [`check_qsa_fa4.py`](check_qsa_fa4.py); FA4 within BF16 noise of
  fp32 masked attention), and the gate is applied after. FA4 was added to
  the serving runtime at training's pin (`setup.sh`; it installs only
  itself). Dense causal FA4 alone (BF16, [`bench_fa4.py`](bench_fa4.py))
  beats FlashInfer's sparse kernel on mid-length prompts (7.1K: 247 µs
  against 473 µs per layer; 16.3K: 1.21 against 1.47 ms; 28.7K: 4.3 against
  3.0 ms), but with the mask it is slower: 574 µs per layer at 7.1K, since
  per-token picks of scattered 4-token blocks leave nearly every 128×128
  tile partial, plus 0.25 ms per layer of index expansion, bitmask and gate.
  7.37 → 7.82 s. Masked attention only pays here if a kernel skips work
  inside partial tiles (gather), which is what FlashInfer's already does.
  Gleipnir 1's MXFP8 attention (cuDNN, D256, dense causal) is exact for QSA
  only up to 2,051 tokens (1 of the 96 prompts).
- **Other QSA kernels (user: which could we try; 2026-12-17).** In the
  runtime: FlashInfer's PrimTS sparse kernel (in use), vLLM's Triton split-K
  NVFP4 kernel (SM11x/12x) and FlashInfer's older paged sparse kernel
  (SM80–90), both per-token gathers without the group's key reuse (the G1
  case FlashInfer's own sweeps rank below G8/G16); training's QSA kernels
  (TileLang gather, FlexAttention and FA4 masks, `qsa_qblock`, whose 16
  queries × 8 heads over their combined keys is the G16 algorithm) all take
  BF16 K/V. PrimTS also takes FP8 queries with NVFP4 K/V, converting K/V to
  FP8 instead of exact BF16 and running QK and PV on FP8 tensor cores;
  `qsa_fp8_query` makes the prepare kernel write FP8 queries (unit scale, as
  vLLM's FP8-cache path). Sparse attention 55.7 → 46.4 ms over the profiled
  prompts, 7.37 → 7.15 s, deterministic; a precision change, scores move as
  much as for the NVFP4 projections' smaller half (mean 0.020, max 0.20,
  no flips).
- **Kernels elsewhere (user: check online and cuDNN frontend; 2026-12-17).**
  cuDNN frontend's Gated Attention Block (experimental) has a QSA mode
  (`QsaSpec`: 4-token blocks, top-k ≤ 512, caller block lists, d256, the
  whole gated attention sub-layer) but serves it on Rubin (SM107) only:
  block-sparse forms are declined on SM100 and SM103 (B300) by name, and its
  K/V caches are BF16 or FP8, not NVFP4
  ([docs](https://docs.nvidia.com/cudnn/operations/Attention/gated_attention_block)).
  FlashInfer's merged `mhc_fused_post_pre` (SM103) fuses GLM-5.3-style mHC
  (dense 24-coefficient mix, Sinkhorn, hidden 4096, one norm), not Qwen 4's
  per-stream norm and rank-256 projections
  ([PR 6789](https://github.com/flashinfer-ai/flashinfer/pull/6789)); vLLM's
  Qwen 4 up + gate mix kernel ([PR 64898](https://github.com/vllm-project/vllm/pull/64898))
  is the one already in this pin. ZenQSA's NVFP4 QSA prefill kernels target
  SM120/121 only.
  Porting either (user asked): cuDNN's QSA prefill tile
  (`sdpa/fwd/kernels/sm107/sparse_d256_f16.py` in cudnn-frontend 1.35.1) is
  built from its SM100 swap-AB decode tile with `tma_gather4` loads, so it is
  likely portable to SM103, but its work item is one query token × one KV
  head (the 8 heads as the MMA's N), each token gathering its own keys: the
  G1 case, without the group key reuse, BF16/FP16 K/V only. Not worth
  porting over FlashInfer's G16 with FP8 queries on NVFP4. FlashInfer's mHC
  kernel computes its small mix on FP32/TF32 CUDA cores; Qwen 4's rank-256
  projections need tensor cores, so only its boundary idea carries over.
- **Hyper-connections without the normalized copy: ceiling (user: rework the
  HC kernels; 2026-12-17).** The plan: the combine writes the residual and
  each stream's RMS scale instead of the normalized streams; vLLM's up +
  gate mix kernel applies the scale and `(1 + w)` in its epilogue, where it
  reads the streams; its down kernel (prefill: 2-SM tiles of 256 rows × 144
  columns, so it walks the streams twice) gets a transform stage scaling each
  shared-memory input tile by its stream's scale, `(1 + w)` folded into the
  weight. A traffic proxy measures the ceiling before any CUDA work: the
  combine without the copy ([`hc_fused.py`](hc_fused.py)
  `hc_combine_rstd`, 94.6 → 66.6 µs at 12K tokens) with the stock down and
  up kernels reading the residual in its place. The sublayer's chain drops
  14% at 3K–12K tokens and 11% at 26K (12K: 198.8 → 171.8 µs); the down and
  up kernels run no faster on the residual, so the whole gain is the
  skipped write, before any cost of the transform stage. Hyper-connections
  are 22% of GPU time, so at most about 3% (0.2 s) end to end.
- **Gated DeltaNet kernels (user: improve or find better ones; 2026-12-17).**
  GDN was 82 ms of 318 in the profiled prompts: NVFP4 projections 20.8,
  the recurrence on FlashInfer 34.1 (CP path for long prompts, chunked for
  short), causal conv 9.7, gated norm 8.4, FP4 activation quantization 5.6.
  FlashInfer's prefill takes `backend="cudnn"` (cuDNN 9.24, frontend 1.35.1,
  already in the runtime); [`bench_gdn.py`](bench_gdn.py), one sequence of
  our shapes, per layer: 3.0K 101.7 → 83.8 µs, 7.1K 213.8 → 150.8 µs, 16.3K
  317.0 → 273.2 µs, 28.7K 543.2 → 432.2 µs, outputs within 0.001; the
  indexed state pool costs nothing here (the 3.2× SM100 slowdown of
  FlashInfer's PR 5492 does not show), and CP from 7.1K would also beat
  vLLM's 8,192 threshold on FlashInfer (176.7 µs). `gdn_cudnn` routes the
  call to cuDNN when it needs no state checkpoints, and from 64 tokens takes
  vLLM's route that reads and writes each sequence's own (zeroed) slot,
  since cuDNN supports no separate write rows. With prefix caching on, vLLM
  exports state checkpoints, which FlashInfer's cuDNN path lacks, so those
  prefills stay on FlashInfer; the trials run without prefix caching. Not
  pursued: a fused gated norm + NVFP4 quantization for the output
  projection (vLLM fuses norm and quantization only in torch.compile passes;
  at most about 1.5%) and the conv kernel (9.7 ms at about 4.4 TB/s).
- **Lower-precision dense projections, microbenchmark**
  ([`bench_projections.py`](bench_projections.py), activation quantization
  included, unfused). Per request at 12,000 / 3,000 tokens, all dense
  projections (Gated DeltaNet in/out, attention QKV/O, shared expert) take
  20.9 / 5.2 ms in BF16, 20.4 / 5.7 ms in FP8 with dynamic per-token
  activations (the stock recipe's choice; no gain, as Red Hat's build showed),
  16.6 / 5.1 ms in FP8 with a static activation scale and 13.3 / 4.9 ms in
  NVFP4. Nearly all of the gain is in the Gated DeltaNet and attention
  projections (the shared expert's small GEMMs get slower): NVFP4 there
  would save about 0.6 ms per 1K prompt tokens, roughly 0.7 s of the 96
  trajectories. Training kept these projections in BF16 (only the routed
  experts were NVFP4), so serving them quantized is a quality question for
  the user.
- **Profile of the adopted stack** (`profile_adopted`: gated norm, PLE in
  HBM, deterministic CuTe DSL MoE, NVFP4 KV and FP8 indexer cache; 24
  length-stratified prompts, 8.84 s on the 96). GPU busy 2,055 ms; kernel
  time 2,183 ms counts the MoE finalize's dependent-launch wait twice.
  Gated DeltaNet 30% (input projection GEMM 14%, near BF16 peak; recurrence
  9%; conv 3%; norm 2%), experts 21% net (NVFP4 GEMMs 11%), sparse
  attention 20% (attention kernel 13%, at about a quarter of BF16 peak;
  projections 4%), hyper-connections 19% (combine-norm 9%, near HBM
  bandwidth; up/gate mix 5%; down 4%), block selection 3%. The BF16 dense
  projections together are 19%.
- **GPU idle time on the adopted stack (user: measure it; 2026-12-17).**
  [`idle_gaps.py`](idle_gaps.py) on stackless traces of all 96 requests
  (`profile_prefill.py --no-stack`, `results/qwen4_latency/idle_trace/`),
  against the unprofiled timed passes: kernels keep the GPU busy for 94.3%
  of wall time; 395 ms of 6,950 ms is idle. By prompt length: under 4,096
  tokens 3.15 ms per request (12.2% of their time), 4,096–8,192 3.09 ms
  (7.9%), 8,192–16,384 6.99 ms (10.1%), longer 3.33 ms (2.8%). So about
  3.1 ms per request is fixed host work outside the kernels (intake,
  scheduling, input preparation, sampling, return), and the 23 prompts
  above the largest CUDA-graph size (8,192) run eagerly and wait on kernel
  launches for about 3.9 ms more each (90 ms in all, 1.3%). Larger capture
  sizes earlier gave no gain (`graphs_16k`), consistent with padding to the
  next size costing about what the graph saves. Even the profiler without
  stacks slows the host enough that traced spans exceed the unprofiled wall
  time, so the traces bound the idle time but do not apportion the fixed
  3.1 ms.
- **Host overhead apportioned (user: check what causes it; 2026-12-17).**
  [`host_timeline.py`](host_timeline.py) times vLLM's request path
  in-process with plain timers and CUDA events (in-process passes 6.93 s,
  the same as multiprocess, so the engine-core IPC costs nothing
  measurable). Graph-replayed prompts: the forward pass keeps the GPU busy
  throughout (22.6 ms forward vs 22.65 ms kernel busy under 4K tokens); the
  idle time is about 1.9–2.6 ms before the forward and 0.35 ms after, spread
  over many small steps: attention metadata 0.63–0.81 ms (GDN builder
  0.20), request intake 0.25–0.97 ms (grows with the token-ID list), runner
  request state 0.29–0.39, sampling 0.31–0.37, input preparation 0.17,
  scheduling 0.14. Eager prompts: vLLM's eager forward costs about 67 ms of
  CPU at any length (Python in FlashInfer's CuTe DSL wrappers for MoE and
  GEMMs, GDN and QSA wrappers, autotuner cache lookups, dataclass copies),
  so prompts of 8,193–16,384 tokens, whose kernels take about 62 ms, wait
  about 7.5 ms on launches; above 16K the GPU work hides it. CUDA graphs up
  to 16,384 remove that wait (`graphs_16k_v2`).
- **Interactive latency: text requests (user: what a user would feel;
  2026-12-17).** The paper's serving client
  ([`agent_benchmark.py`](../../../src/gleipnir/serving/agent_benchmark.py))
  sends rendered prompt text, so its latency includes server tokenization;
  this benchmark had sent token ids. `agent_bench.py --text` sends the Qwen 4
  rendering of each prompt (`render_text`; the data file's text is the Qwen
  3.5 wrapper, without Qwen 4's reasoning-effort header) after checking that
  the server's ids equal the reference ids for all 96 (they do). Adopted
  stack, one server run each (`results/qwen4_latency/interactive/`): ids
  7.12 s (repeats 7.09–7.35), p50 60.5 ms; text **7.95 s**, p50 67.9 ms.
  Paired per prompt, text adds a median 2.8 ms under 4K tokens, 4.6 ms at
  4K–8K, 8.3 ms at 8K–16K and 15.7 ms above. That is vLLM's Qwen 4
  tokenizer (`tokenizer_mode='qwen4'`, a slow Transformers tokenizer around
  tiktoken): 7.13 ms median per prompt, 833 ms over the 96, where calling its
  tiktoken encoding directly (`allowed_special="all"`) gives the same ids
  in 1.40 ms median, 159 ms in all.
- **Faster Qwen 4 tokenization (user: patch, then Gigatoken; 2026-12-17).**
  `qwen4_fast_tokenize` sends plain text prompts in vLLM's cached tokenizer
  straight to Qwen 4's tiktoken encoding (`allowed_special="all"`, as the
  tokenizer's own `encode`), keeping the slow path for offsets, pairs and
  batches: 1.36 ms median per prompt against 7.11 ms, ids equal to the slow
  path and the reference on all 96, with and without truncation. With
  `GLEIPNIR_GIGATOKEN_JSON` set it uses Gigatoken 0.11.0 instead, on a Qwen 4
  `tokenizer.json` built and checked by [`gigatoken_json.py`](gigatoken_json.py)
  (Gigatoken fails to load `tiktoken.model` itself, a Rust assertion; the
  file is Qwen 3.5's, revision `851bf6e8`, whose BPE vocabulary and split
  pattern equal Qwen 4's token for token, without its NFC normalizer and
  with Qwen 4's 276 special tokens; Gigatoken then matches tiktoken on the
  96 prompts, every special token and 514 varied texts, including
  decomposed Unicode and reserved-token literals): 0.118 ms median. Server,
  text requests, one run each (`results/qwen4_latency/interactive/`):

  | Tokenization | 96 trajectories | p50 | Over token ids, paired median (<4K / 4–8K / 8–16K / >16K) |
  |---|---:|---:|---|
  | stock (slow Transformers) | 7.95 s | 67.9 ms | +2.8 / +4.6 / +8.3 / +15.7 ms |
  | `qwen4_fast_tokenize` (tiktoken) | 7.27 s | 61.7 ms | +0.2 / +0.5 / +1.3 / +2.4 ms |
  | with Gigatoken (adopted, user) | **7.03 s** | 60.0 ms | −0.4 / −0.4 / −0.5 / −1.2 ms |
  | token ids (no tokenization) | 7.12 s | 60.5 ms | |

  With Gigatoken, text requests beat token ids: the JSON list of ids is
  larger to send and parse than the text.
- **Length sweep against Gleipnir 1 (user: a curve to 1M tokens, compared
  with Gleipnir 1; 2026-12-17).** `agent_bench.py --sweep` repeats Gleipnir
  1's single-request sweep (`serving_concurrency/lengths.py`, the report's
  `giga01`): its synthetic text at powers of two from 256 tokens, 5 timed
  repeats below 131,072 and 3 from there after one warmup, text requests.
  Qwen 4 is native to 1M, so the top point is 1,048,575 tokens (the decision
  token needs the last position); Gleipnir 1 used YaRN from 262,144. Adopted
  stack, Gigatoken, B300 (`results/qwen4_latency/length_sweep/`, figure
  `length_sweep_vs_gleipnir1.svg` from
  [`plot_length_sweep.py`](plot_length_sweep.py)); Gleipnir 1 ran on a
  B200, and was never length-swept on a B300 (its B300 trial, on the 96
  trajectories, was 6.6% slower for the 4B and 8.5% faster for the 27B):

  | Tokens | Gleipnir 1 4B | Gleipnir 1 27B | Gleipnir 2 35B | vs 4B | vs 27B |
  |---:|---:|---:|---:|---:|---:|
  | 256 | 10.3 ms | 16.7 ms | 11.4 ms | 1.10× | 0.68× |
  | 1,024 | 10.7 ms | 26.3 ms | 15.3 ms | 1.43× | 0.58× |
  | 4,096 | 26.3 ms | 77.7 ms | 29.5 ms | 1.12× | 0.38× |
  | 16,384 | 73.6 ms | 313.8 ms | 91.3 ms | 1.24× | 0.29× |
  | 65,536 | 375.7 ms | 1.52 s | 379.2 ms | 1.01× | 0.25× |
  | 131,072 | 986.3 ms | 3.80 s | 801.3 ms | 0.81× | 0.21× |
  | 262,144 | 2.93 s | 10.71 s | 1.81 s | 0.62× | 0.17× |
  | 524,288 | 9.79 s | 34.68 s | 4.51 s | 0.46× | 0.13× |
  | 1,048,576 | 36.33 s | 125.90 s | 13.14 s | 0.36× | 0.10× |

  The 35B is slower than the 4B below 64K tokens (by 10–43%) and faster
  above, 2.8× at 1M; it is faster than the 27B everywhere, 9.6× at 1M. Its
  throughput peaks at 180K tokens/s at 16–32K and still gives 80K tokens/s
  at 1M (4B 29K, 27B 8K): with sparse attention in 10 of 40 layers its
  latency grows far more slowly than dense attention's.
- **Why the curve is not linear (user: expected sparse attention to scale
  better; 2026-12-17).** Fitting `latency = a·n + b·n²` to 256K–1M gives the
  35B a quadratic term 4.4 times smaller than the Gleipnir 1 4B's (54% of its
  1M time against about 87%) but a 40% larger linear term (a larger model).
  A profile of one 1,048,000-token prompt on the adopted stack
  (`results/qwen4_latency/long_profile/`): block selection is 7.48 s of
  13.5 s of kernels, sparse attention only 1.46 s. Selection scores every
  earlier block for every query, which is quadratic: indexer logits
  (`_qsa_mqa_paged_prefill_kernel`, Triton) 2.23 s, vLLM's gvr_2 top-k
  1.33 s, and 3.89 s in `settle`, our own determinism pass
  ([`canonical_topk.py`](../../evaluation/qwen4_ood/canonical_topk.py)),
  which rescans each row so that ties at the 512th score go to the earliest
  blocks. [`bench_topk.py`](bench_topk.py) (1,024 rows, exact against the
  canonical answer in every case): FlashInfer's own radix top-k with
  `tie_break=SMALL, deterministic=True` is exact but no faster (671 µs at 1M
  against 1,062); a split pass (`GLEIPNIR_CANONICAL_SETTLE=split`) counts
  each row's ties at the k-th score in parallel, sorts the given set where no
  tie lies outside it, and rescans only the other rows: 1,062 → 376 µs at 1M,
  291 → 128 µs at 256K with fp32 scores (no worse with heavy bf16 ties at
  long rows; slower below 32K tokens, where it falls back to the old pass).
  Adopted (user). `settle_split` trial: all 96 scores bitwise equal, 7.08 s (offline 6.85).
  Length sweep (`length_sweep/split`): 262,144 tokens 1.81 → 1.73 s (−4%),
  524,288 4.51 → 4.10 s (−9%), 1,048,575 13.14 → **11.08 s** (−16%; 3.3×
  the Gleipnir 1 4B's 36.3 s); below 32K unchanged within noise.

  Indexer logits next (user, 2026-12-17). Qwen 4's indexer has 4 query heads
  and 1 key head of dimension 128, FP8 keys without scales and no head
  weights; FlashInfer's DeepGEMM-style FP8 MQA logits kernels serve only 32
  or 64 heads on SM103 (`dense_route_available`), and DeepGEMM is not in the
  runtime. [`bench_indexer.py`](bench_indexer.py) sweeps the Triton
  kernel's tiles (one request, 2,048 rows × 65,536 blocks at 256K tokens,
  512 rows × 262,144 at 1M; outputs bitwise equal for every config): the
  stock tile (32 rows × 64 keys) is within 2–3% of the best, about 220 µs
  per call, and a variant computing the tile row-major for contiguous
  stores is slower (348 µs). Each call writes 537 MB of FP32 logits, so
  the kernel runs at about 2.4 TB/s of stores, a third of the B300's
  bandwidth; the quadratic cost left (logits 2.2 s, top-k 1.3 s and
  settling about 1 s at 1M) comes from materializing a score for every
  query-block pair. Removing it would take a fused logits + top-k kernel
  that keeps each row's top 512 on chip (FlashInfer's
  `dsa_indexer_det_topk` does this for SM120 only).

  Fused selection (user: "Build fused kernel"; negative result, not wired
  in). [`fused_select.py`](fused_select.py) never writes the logits matrix:
  a pass with the stock kernel's arithmetic stores only the maximum of each
  group of 16 blocks, gvr_2 picks the 512 best groups (their smallest
  maximum `T` is at most the true 512th score), per-row kernels recompute
  the chosen groups' scores and select exactly, and rows whose 512th score
  equals `T` with that maximum tied in an unchosen group rescan every such
  group. [`bench_fused.py`](bench_fused.py): bitwise equal to the adopted
  path (gvr_2 + split settling) on random, heavy-tie (8 distinct keys),
  all-zero and two-request cases. Per 2,048 rows it is not faster: 1.87 ms
  against 2.10 at 1M, 1.14 against 0.55 at 256K, 1.00 against 0.16 at 64K.
  Rescoring 8,192 blocks per row reads as many keys per row as the dense
  pass, which shares each key tile across 32 rows (about 0.9 ms per 2,048
  rows at any width); groups of 4 cut rescoring to 0.25 ms but most rows
  then hit the tie rescan (select 2.2 ms at 1M), and groups of 8 sit in
  between (1.97 ms against 1.27 without gvr_2). The group-max pass itself
  is 0.77 ms against the stock kernel's 0.87: on its own (512 rows ×
  262,144 blocks) the multiply with loads takes 119 µs, adding ReLU and the
  head sum costs nothing, the stock kernel's per-tile stores bring it to
  218 µs, and the 16-block maxima reduce across threads (about 190 µs).
  What remains: an indexer kernel that keeps each row's running top 512
  on chip (a CuTe kernel, as FlashInfer's SM120 `dsa_indexer_det_topk`),
  bounded by about 120 µs per 512 rows at 1M against 218 + top-k + settling
  today.
- **Where the rest goes.** Per request, the host adds about 3.8 ms beyond GPU
  busy time, roughly constant with length: request intake, scheduling and
  per-request state setup before the first kernel, and on short prompts
  FlashInfer re-planning sparse attention in each of the 10 attention layers
  (vLLM notes the same: its plan binds each layer's K/V). HTTP adds 1–7 ms per
  request growing with length; that is the JSON token-id list the benchmark
  sends, which text requests would replace with tokenization. The largest
  kernels left run near hardware limits (the Gated DeltaNet input projection
  at 83% of BF16 peak, the hyper-connection norm near HBM bandwidth), apart
  from the sparse-attention kernel (about 24% of BF16 peak at 11K tokens) and
  the NVFP4 expert GEMMs.

## Round 2: toward 200K tokens/s (2026-12-23)

**Target (user).** 200K prompt tokens/s one request at a time: the 96
trajectories in 5.97 s, from 7.03 s with text requests. The kernels were
written, compiled and reviewed without a GPU so that Pod time goes to
measuring. The savings below were estimated from the recorded profile (6.56 s
of busy GPU time over the 96 prompts); [measured results](#round-2-measured-2026-12-23)
follow.

| Arm | What changes | GPU time it touches | Expected saving |
|---|---|---:|---:|
| `r2_hc_fp8` | Hyper-connections keep their normalized streams in E4M3: a Triton combine and two CUDA kernels ([`hc_fp8.py`](hc_fp8.py), [`csrc/hc_fp8.cu`](csrc/hc_fp8.cu)), from 1,024 tokens | 1.58 s | 0.30 s |
| `r2_hc_fp8_fp4` | The up + mix kernel also writes its output in NVFP4, which the next GEMM otherwise quantizes itself | 0.16 s | 0.13 s |
| `r2_select` | Scores, top 512 and tie order of block selection in one kernel ([`csrc/qsa_select.cu`](csrc/qsa_select.cu)) | 0.25 s | 0.15 s |
| `r2_fold` | The shared expert, BF16 today, becomes an NVFP4 expert of the routed kernel ([`shared_fold.py`](shared_fold.py)) | 0.32 s | 0.20 s |
| `r2_all` | Everything | | 0.78 s: 6.25 s, 191K tokens/s |

So these alone are expected to fall short of 200K. The remaining 0.28 s would
have to come from the cuDNN Gated DeltaNet prefill (`gdn_cudnn`, about 0.14 s;
the user kept FlashInfer because prefix caching needs its state checkpoints)
and the host's 2 ms per request.

- **Hypothesis.** The hyper-connection kernels are bound by memory bandwidth,
  so halving the streams' bytes shortens them; the other arms remove passes.
- **Accepted when** repeats are equal and the 96 scores stay close to
  `r2_base` (look closer above 0.3 or at several flips). `r2_hc_fp8_fp4` and
  `r2_select` do the same arithmetic as what they replace, so they should
  match their base bitwise; a difference there is a bug, not noise.
- **Stop** an arm that fails [`check_200k.py`](check_200k.py), or that saves
  under 0.05 s offline.
- **What moves scores.** E4M3 streams and down weights add 3.7–3.8% relative
  error to the down projection against 0.16–0.17% in BF16 (six real sublayers
  of layers 1, 20 and 38, random streams). The scale per sublayer is chosen so
  the streams cannot saturate. Training saw the shared expert and the streams
  in BF16.
- **Selection.** The device code is FlashInfer v0.7.8's SM103 indexer, which
  takes full prefills only because it bounds a request's keys by its query
  span. `csrc/build.sh` changes two lines to bound them by the block table, so
  cached prefixes and CUDA graphs padded with empty requests work; rows are
  still limited by their visible blocks. Prompts past 32K tokens keep vLLM's
  path.
- **Fold.** FlashInfer's routing sort needs a multiple of four experts, so
  three empty experts pad 257 to 260.
- **Checked without a GPU:** `csrc/build.sh` compiles both CUDA files with
  nvcc 13.4.92; the combine kernel compiles to PTX with saturating E4M3
  conversion and vector loads and stores; every patch applies to the pinned
  sources ([`check_patches.py`](check_patches.py)); the folded weights match
  vLLM's own expert layout byte for byte; CPU tests in `test_200k.py`.

Run on a B300 after copying the library and artifacts the script names:

```bash
bash experiments/serving/qwen4_latency/csrc/build.sh      # off the Pod, no GPU
bash experiments/serving/qwen4_latency/pod_200k.sh        # on the Pod
```

`check` runs first and stops the script if a kernel is wrong. Trials took 4–5
minutes each in the first round.

### Round 2, measured (2026-12-23)

One B300, the user's rules: 200K counts only with one request at a time (low
latency matters too), gains must carry over to regular serving, and from the
caching work on, **prefix caching is on**. The arms were measured together, not
one by one. `check_200k.py` passed (selection identical in 12 layouts, NVFP4
output byte-identical, FP8 error 1.8–3.8%).

| Stack, token-id requests, one at a time | Server | Offline |
|---|---:|---:|
| Adopted stack, caching off (17 Dec, another B300) | 7.03 s | 6.86 s |
| New kernels, graphs to 16K (`r2_all`) | 7.29 s | 6.96 s |
| + graphs to 32K in steps of 512 (`graphs_32k_fine.json`) | 6.92 s | |
| + CPU pinning to the GPU's socket | 6.84 s | 6.60 s |
| + fused selection taking vLLM's cache pages (`r2_all_sel2`) | **6.80 s, 175.6K tokens/s** | 6.54 s |

Eager prompts of 16–22K tokens waited on kernel launches, hence the larger
graphs. Scores against the adopted stack: repeats identical, largest shift
0.138. Summed kernel time fell from 7.17 to 6.63 s.

**Regular serving, prefix caching on** ([`regular_serving.py`](regular_serving.py),
every prompt under its own cache salt unless reuse is the point):

| Scenario | Adopted | New | New + shared metadata |
|---|---:|---:|---:|
| Fresh, one at a time (two passes) | 8.33, 8.12 s | 7.28, 7.15 s | 7.14, 7.04 s |
| Fresh, two at a time | 7.49 s | 6.57 s | 6.47 s |
| Fresh, eight at a time | 6.31 s | 5.78 s | 5.77 s |
| 24 conversations of 4 growing turns, no reuse | 6.70 s | 5.97 s | 5.85 s |
| The same, reusing earlier turns (59% cached) | 3.88 s | 3.64 s | 3.54 s |
| The same, eight conversations at a time | 2.31 s | 2.06 s | 2.05 s |
| Prompt text, one at a time (two passes) | | | **6.95, 6.95 s (171.9K tokens/s)** |

Reusing a cached prefix moves scores by at most 0.086 with no flips on the new
stack (0.117 on the adopted one). A first version of the test cut the closing
question off the shorter turns and so reported large, meaningless gaps.

**What caching costs** (`host_timeline.py --prefix-caching`, in-process, 96
prompts): 6.50 s off, 6.74 s on, 6.60 s with the patches below. Kernels barely
change; the cost was CPU time with the GPU idle. vLLM shares recurrent
metadata between layer groups except when a prompt saves a checkpoint, and then
rebuilt all of it per group, including per-token convolution tables that the
fused prefill convolution never reads. `share_checkpoint_metadata`
([`prefix_metadata.py`](prefix_metadata.py)) and `lazy_conv_tables` cut the
builder from 211 to 24 ms. Scores are bit-identical
to the run without them in every scenario except eight cached conversations at
once (91 of 96; its batches depend on arrival timing, not repeated to confirm). What remains is mostly block
hashing (35 ms), scheduling (16 ms) and checkpoint copies.

**MoE finalize** ([`csrc/moe_finalize.cu`](csrc/moe_finalize.cu),
[`check_finalize.py`](check_finalize.py)): byte-identical to FlashInfer's and
faster up to about 7K tokens, but both are near memory bandwidth beyond that
(about 0.03 s over the 96 prompts by estimate). Wired in for round 3 as
`GLEIPNIR_EXPERT_FINALIZE=1`, to be judged on the server.

**The server** adds 0.39 s over the 96 prompts with token-id requests, 3 ms for
short prompts and 5.4 ms past 16K tokens, where encoding, decoding and
validating the id list takes about 4 ms at 28.7K tokens. Text requests avoid most
of that and score identically.

**No CPU hotspot is left** (`host_timeline.py --cprofile`, `regular_serving.py
--profile-server`). The 4.7 ms per request before the forward pass is spread
over some 15 steps of 0.1–0.4 ms (attention metadata, request intake, staged
uploads, scheduling). The server adds 2.5 ms to short and 3.5 ms to long text
requests (0.28 s over the 96), also spread out; tokenizing is 0.02 s of it.

**Residual written every second sublayer** (`defer_residual`, `check_residual.py`,
`pod_200k.sh regular_defer`). Skipping the write before attention and redoing
the sum in the MLP combine is byte-identical and 4–5% faster per layer (0.376 →
0.360 ms at 28.7K tokens). It was first dropped on an estimate of 0.025 s, then
measured on the server: scores bit-identical in all nine scenarios (96/96 each)
and every scenario faster. One at a time with caching on, fresh ids 7.14/7.04 →
7.05/6.94 s and text 6.95/6.95 → **6.91/6.90 s, 173K tokens/s**. It is part of
the new stack from here on; the long prompts below ran without it.

**Prompts of 40K to 1M tokens** (`pod_200k.sh long_new long_old`; trajectories
joined to each length, one request at a time, best of two). The new stack stays
ahead, by less as vLLM's own kernels take over; repeats are identical.

| Tokens | Adopted | New | Faster | Reused prefix, adopted → new | Fresh score, adopted → new |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40,000 | 0.243 s | 0.226 s | 7% | 46 → 47 ms | 0.202 → 0.165 |
| 131,072 | 0.836 s | 0.778 s | 7% | 70 → 65 ms | 0.029 → 0.029 |
| 262,144 | 1.821 s | 1.707 s | 6% | 103 → 103 ms | 0.953 → 0.940 |
| 524,288 | 4.286 s | 4.068 s | 5% | 165 → 173 ms | 0.438 → 0.407 |
| 1,048,000 | 11.287 s | 10.873 s | 4% | 303 → 314 ms | 0.469 → 0.378 |

Reusing the prefix moves these scores by up to 0.21 on the adopted stack (at 1M,
across 0.5) and 0.09 on the new one (at 524K). One joined prompt per length says
nothing about quality; it does say thresholds for very long prompts should be
fitted with caching as deployed.

**Where this leaves 200K** (5.97 s, one at a time, caching on): 0.93 s short,
with no identified change worth more than about 0.1 s (a gated norm that writes
NVFP4, about 0.09 s; trimming CPU steps one by one, perhaps 0.1 s).

### Round 3, designed (2026-12-23): combine, norm and down in one kernel

Written before renting; the results are in
[Round 3, measured](#round-3-measured-2026-12-23).

- **Why not one kernel for the model.** Kernels keep the GPU busy through the
  forward pass, and its cost per token is flat from about 12K tokens (5.0 µs,
  4.9 at 28.7K, against 11.2 at 1.7K). Paying the flat rate at every length
  would take 5.85 s instead of 6.11 s, so removing all fixed launch cost is
  worth about 0.3 s at most.
- **Why not all three hyper-connection steps.** The up projection needs a
  token's low rank, which sums over all four streams, so its 8 KB of normalized
  streams would have to stay on chip: 1 MB for 128 tokens, against 227 KB.
- **What is fused** (`GLEIPNIR_HC_FUSE=1`, `hc_fuse_fp8_kernel` in
  [`csrc/hc_fp8.cu`](csrc/hc_fp8.cu)). One CTA combines and norms up to 64
  tokens of one stream, stores the residual and streams as before, and keeps the
  E4M3 rows in shared memory (128 KB) as the operand of the down projection's
  MMAs, stream after stream into one accumulator. The down kernel's 8 KB read
  per token (twice, once per weight tile) goes, and its multiplications run
  while other CTAs load. It covers the plain, deferred and twice-combined
  residual. Rows are shared out evenly between CTAs; whole 64-row tiles would
  leave a quarter of the GPU idle in the last round at 28.7K tokens.
- **Same bytes intended.** The arithmetic follows the Triton kernel's PTX from
  the B300, down to the order of the norm's sum, and the MMAs keep their K
  order. The PTX instruction counts agree; only a GPU can confirm the bytes.
- **Expected saving.** The down kernel is 187 ns of 4,900 per token at 28.7K,
  0.22 s over the 96 prompts, and that is the ceiling. Likely 0.1–0.2 s: weight
  traffic rises to 24–35 KB per token (about 10 now), and a CTA pauses its loads
  while its operand is multiplied. Below 4,096 tokens
  (`GLEIPNIR_HC_FUSE_MIN_TOKENS`) the separate kernels stay.
- **Accepted when** `fuse_check` ([`check_fuse.py`](check_fuse.py)) finds equal
  bytes at every length and mode, and `regular_fuse` gives scores identical to
  `regular_defer` and is faster on the server, however little. The threshold is
  set from `fuse_check`'s times, by length. **Stop** if it is slower at every
  length, or if a byte difference cannot be explained.
- **To run:** `pod_200k.sh fuse_check regular_fuse` after the usual setup, with
  the library rebuilt by `csrc/build.sh`.

### Round 3, designed (2026-12-23): expert outputs in E4M3

Written before renting; the results are in
[Round 3, measured](#round-3-measured-2026-12-23).

- **Where the MoE's time goes** (kernel time not overlapped by an earlier
  kernel, µs per layer, round 2 traces):

  | Prompt tokens | FC1 + activation | FC2 | Weighted sum |
  |---|---|---|---|
  | 28,744 | 264 | 287 | 214 |
  | 12,297 | 130 | 129 | 97 |
  | 4,867 | 74 | 65 | 42 |
  | 1,716 | 58 | 38 | 14 |

  FC2 does half of FC1's multiplications and takes longer, so it probably waits
  on memory. Each token's nine expert outputs are 4 KB each in BF16, written by
  FC2 and read by the sum: 2.1 GB per layer at 28.7K tokens, far past the L2.
- **Why not a fused MoE kernel.** A token's nine experts are computed in
  different CTAs, so the sum cannot stay on chip; FlashInfer's fused finalize
  adds atomically and does not repeat. Fusing FC1 and FC2 would save only the
  FP4 activations between them, a small stream.
- **What changes** (`GLEIPNIR_EXPERT_FP8`, [`expert_fp8.py`](expert_fp8.py)):
  those rows are stored in E4M3, half the traffic both ways, with one calibrated
  power-of-two range per layer. FlashInfer's FC2 kernel is unchanged: its source
  compiles for the B300 with a saturating E4M3 output, in both cluster shapes
  its tuner chose, and only a type check refused it. The sum is a variant of
  [`csrc/moe_finalize.cu`](csrc/moe_finalize.cu).
- **Not exact.** Repeats should be identical, but scores will move: each expert
  output loses all but three mantissa bits before the sum. Judged by the rule
  for kernels (deterministic, the 96 scores close to `regular_defer`).
- **Ruled out by the tuner:** 256-row expert tiles would halve weight reads, but the
  tuner measured them on the B300 and chose 128 rows at every length with nine
  experts per token.
- **Expected saving:** at most 0.18 s from the sum and 0.2 s from FC2 if memory
  is what limits both; likely 0.15–0.35 s. With the fused hyper-connection
  kernel that is roughly 180–190K tokens/s, still short of 200K without the sparse attention below.
- **Accepted when** `expert_check` ([`check_expert_fp8.py`](check_expert_fp8.py))
  passes, `regular_sum` (BF16 rows, our sum kernel) scores identically to
  `regular_defer` and is faster, and `regular_expert8` is faster than
  `regular_sum` with close, repeatable scores. **Stop** the E4M3 rows if the
  server gains nothing or scores move by more than about 0.3 or flip several
  verdicts.
- **To run**, in the same session as the fused kernel (library interface
  version 4): `pod_200k.sh fuse_check expert_check calibrate_experts
  regular_defer regular_fuse regular_sum regular_expert8 regular_expert8_fuse`. `regular_defer`
  is repeated on the new machine, so leave its old results off the Pod. Set the
  tokens per block (`GLEIPNIR_EXPERT_BLOCK`, 4) from `expert_check`'s times.

### Round 3, designed (2026-12-23): direct sparse attention

Written before renting; the results are in
[Round 3, measured](#round-3-measured-2026-12-23).

- **Where the time goes** (GPU time over the 96 prompts, round 2 traces):
  attention 0.62 s, prepare 0.12, selection 0.12, scoring 0.04, gate
  multiply 0.04, unpacking the selection 0.03, attention metadata 0.02.
- **Attention** ([`qsa_direct.py`](qsa_direct.py), patch `qsa_direct`). A fork of
  FlashInfer's direct NVFP4 kernel, newer than the server's version:
  `csrc/build_qsa_prims.sh` fetches it at a pinned commit and applies
  [`csrc/qsa_prims.patch`](csrc/qsa_prims.patch). It decodes the selected 4-bit
  K/V rows on chip instead of through a conversion kernel's memory. The fork
  - runs QK on E4M3 (half the multiplication time of BF16) and keeps V exact in
    BF16, where the present path rounds both;
  - multiplies by the gate's sigmoid while storing, so the separate multiply
    goes, and reads the gate from the QKV projection, so prepare stops copying
    it (`qsa_fp8_query_gate_view`): about 32 of 60 KB of traffic per token;
  - accepts vLLM's cache layout (K beside V, any page stride), which upstream
    would silently hand to its slower path;
  - blends a tile split between two CTAs in a fixed order, not in the order they
    finish, so that repeats are identical.
- **Selection** ([`csrc/qsa_select.cu`](csrc/qsa_select.cu)) writes block ids
  directly; the unpacking kernel and its buffer are gone. Same bytes intended.
- **Expected saving:** about 0.14 s from the attention kernel, up to 0.1 s from
  the gate and 0.03–0.05 s from selection: 0.2–0.3 s of the 0.93 s that
  separates 173K from 200K tokens/s. With the two kernels above, 0.45–0.9 s.
- **Regular serving.** One compiled kernel serves every length, cached prefix
  and batch. vLLM's own path stays for decoding, for prompts whose metadata does
  not fit in shared memory, and wherever the kernel declines (it says why once).
- **Accepted when** `check` (selection) and `qsa_check`
  ([`check_qsa_direct.py`](check_qsa_direct.py): error against FP32 at most 1.1
  times the present kernel's, equal bytes on repeats and in CUDA graphs) pass,
  and `regular_qsa` is faster than `regular_defer` with close, repeatable scores
  (not exact: V is no longer rounded). `regular_qsa_bf16` is the fallback if the
  E4M3 scores move too far. **Stop** if neither is faster on the server.
- **To run:** `pod_200k.sh check qsa_check regular_qsa regular_qsa_bf16
  regular_round3` with the steps above; `regular_round3` combines all three
  kernels.

### Round 3, measured (2026-12-23)

B300 Pod `4vmgr0rjh72czl`, 17:49 to 18:35 UTC, prefix caching on, stack
`regular_defer` as the baseline. Its 96 scores equal those of the earlier B300.
Seconds for the 96 trajectories (two passes), and the score differences from
the baseline:

| Arm | Text, one at a time | Best | Multi-turn, fresh / cached | Max \|Δ score\|, flips |
|---|---|---|---|---|
| `regular_defer` (baseline) | 6.920, 6.999 | 172.6K tokens/s | 5.765 / 3.516 | |
| `regular_sum` (our sum kernel, BF16) | 6.908, 6.957 | 172.9K | 5.812 / 3.522 | 0, 0 |
| `regular_expert8` (E4M3 expert outputs) | 6.780, 6.803 | 176.2K | 5.818 / 3.728 | 0.154, 2 |
| `regular_round3` (the same with direct attention) | 6.843, 6.849 | 174.5K | 5.582 / 3.285 | 0.174, 1 |
| `regular_fuse` (fused hyper-connections) | 7.526, 7.503 | 159.2K | 6.413 / 3.775 | 0, 0 |

Repeats are identical in every arm. The flipped verdicts score 0.47 to 0.62.

- **E4M3 expert outputs: faster**, 0.14 and 0.20 s. In the traces the sum
  and FC2 take 0.25 s less. The cached multi-turn pass was 0.21 s slower, but
  0.23 s faster in `regular_round3`, which has the same expert kernels. Each
  ran once, so repeat that scenario before adopting.
- **Our sum kernel: exact, and 0.01 to 0.05 s faster** in the four one-at-a-time
  passes. The other scenarios moved by up to 0.05 s either way.
- **Fused hyper-connections: exact but 0.5 to 0.6 s slower**; `fuse_check` had it
  40 to 100% slower at every length. Dropped under its stop rule.
- **Direct attention: slower on fresh prompts.** Attention takes 0.82 s of the
  traced prompts against 0.61 s, 0.65 s with the gate multiply it absorbs. It
  only ties at 1.7K tokens. `regular_qsa` and `regular_qsa_bf16` were not run:
  the evidence is `regular_round3` against `regular_expert8`, the traces and the
  timings below.
- **Why it is slower.** `qsa_check` used random block selections, which hid most
  of the gap. On selections dumped from real prompts (ms per layer; "hot" puts
  every K/V page at one address, which removes most memory loading):

  | Prompt, layer | Ours, E4M3 QK | Ours, BF16 | vLLM, FP8 | Hot: ours E4M3 / BF16 / vLLM FP8 |
  |---|---|---|---|---|
  | 28.7K, 0 | 2.43 | 2.28 | 1.99 | 2.10 / 1.91 / 1.88 |
  | 28.7K, 4 | 3.01 | 2.80 | 2.39 | 2.60 / 2.35 / 2.27 |
  | 28.7K, 9 | 2.30 | 2.16 | 1.87 | 1.99 / 1.81 / 1.77 |
  | 26.9K, 9 | 2.61 | 2.48 | 2.17 | 2.58 / 2.46 / 2.16 |

  These vLLM times are at 8 queries per group, its default; the server runs it
  at 16, as our kernel does, so read the gap from the traces instead: at 28.7K
  about 2.0 ms a layer against 2.65.

  Loading explains about half of the gap at 28.7K and almost none at 26.9K, so
  most of it is work on chip. E4M3 QK does not beat BF16, so multiplication is
  not the limit either. Decoding the 4-bit rows and writing them to shared
  memory is the likely cause, not isolated by a test. The fork does beat vLLM's
  BF16 kernel by about 20%.

**Where that leaves 200K.** The best stack takes 6.78 s, 0.81 s from the target.
Largest traced kernel times in the combined stack: attention 0.81 s (about 0.61
on vLLM's path), GDN recurrence 0.80, FC1 0.50, FC2 0.39, dense GEMMs 0.53,
hyper-connections 1.11 together. No kernel here has a known saving that size.

Results are in `results/qwen4_latency/` (`r3_*`, `regular_*`; the dumped
selections in `r3_selections/`).

### Round 4, designed (2026-12-23): the direct attention kernel again

Written without a GPU; results are in the next section.

- **Hypothesis.** The round 3 kernel loses to vLLM's on work per tile, not on
  geometry: both use groups of 16, 128-row tiles and the same split of threads.
  Per tile of 128 keys at 28.7K, ours takes about 4,200 clocks and vLLM's 3,050
  (from trace times and tile counts). vLLM decodes K and V to E4M3 with
  one multiply per four values; ours converts values to BF16, multiplies
  in pairs, converts K back, and keeps V in BF16, twice the bytes in shared
  memory. Which of these costs the time is not known, so each change is a
  variant of its own (`GLEIPNIR_QSA_KERNEL`, `VARIANTS` in
  [`qsa_direct.py`](qsa_direct.py)):

  | Variant | Change | Same bytes as `round3` |
  |---|---|---|
  | `round3` | none (default) | |
  | `packed` | K decoded with the four-value multiply | intended |
  | `defer` | output rescaled only when a row's maximum grows 2^8-fold | no |
  | `fp8v` | `packed`, with V and the probabilities in E4M3 | no |
  | `deep` | `fp8v`, with six tiles of loads in flight, not three | no |
  | `round4` | `deep`, rescaling at 2^3-fold growth | no |

- **Precision.** `fp8v` rounds V to E4M3, as vLLM's kernel does now.
  Probabilities carry a factor that fills E4M3's range; the row sums carry it
  too, so it cancels, also where two halves of a route are blended. In a CPU
  model on random data, E4M3 V and probabilities add 2 to 3% error to the
  output, and deferring adds at most 0.1% up to the thresholds used.
- **Deferred rescaling.** A new row maximum makes the softmax wait for the
  previous multiplication and rewrite the whole output tile. In the CPU model
  about 90% of tiles do this. Deferring removes nearly all of it when attention
  is spread out and little when it is peaked, so only real scores can tell.
- **Checked without a GPU.** All six variants compile for the B300 with the
  server's CuTe version and spill no registers. The decode loop falls from 314
  to 145 instructions in `fp8v`, with no conversions left. The default kernels
  keep their instruction mix, up to barrier setup and one duplicated scale
  conversion.
- **Expected saving:** about 0.1 s over the 96 prompts against
  `regular_expert8` if the kernel catches up with vLLM's per tile, from the gate
  multiply and copy it absorbs. That is about 179K tokens/s, not 200K.
- **Accepted when** `qsa_check` passes (error at most 1.1 times vLLM's, equal
  bytes on repeats and graph replay, `packed` equal to `round3`) and a variant
  beats `r4_expert8` on the server in both passes with close, repeatable scores.
  `packed` is kept over `round3` wherever that kernel is used if it is any
  faster. **Stop** the direct kernel if no variant beats `r4_expert8`; the
  timings on real selections alone do not decide it.
- **To run:** `pod_200k.sh qsa_check qsa_time expert8_repeat kernel_round3
  kernel_packed kernel_defer kernel_fp8v kernel_deep kernel_round4
  trace_round4`, after the usual setup, with `csrc/build_qsa_prims.sh` rerun and
  `r2_shared_scales.json`, `r2_expert_ranges.json` and `r3_selections/` copied
  from the box. `expert8_repeat` also repeats the cached multi-turn pass that
  round 3 left open.
- **Not done.** Groups of 32 would decode about 40% less per query but score
  21 to 25% more keys and need two CTAs per tile; it does not pay once decoding
  is cheap.

### Round 4, measured (2026-12-23)

One B300, another host than round 3's, so compare only within this table.
Prefix caching on, one request at a time, seconds; a range spans every pass of
every server start. All arms include round 3's stack (`r4_expert8`).

| Arm | Text prompts | Cached turns | One-at-a-time scores |
|---|---|---|---|
| `r4_expert8`: vLLM's attention | 6.58–6.64 | 3.39 | the reference |
| `round3`, `packed` | 6.69–6.73 | 3.25 | max diff 0.21, 3 flips; the two are equal |
| `defer` | 6.64–6.66 | 3.24 | 0.18, 3 flips |
| `fp8v`, `deep` | 6.58–6.62 | 3.20 | 0.18, 2 flips; the two are equal |
| `round4` (2 starts) | 6.53–6.55 | 3.21–3.22 | 0.16, 1 flip |
| **`lean`** (2 starts): `fp8v`, rescaling at 2^3-fold growth | 6.52–6.56 | 3.18–3.19 | equal to `round4` |
| `lean5`: the same at 2^5 | 6.51–6.55 | 3.18 | 0.24, 3 flips |
| `path_*` (3 starts): below, first set | 6.46–6.50 | 3.14–3.16 | equal to the same kernel |
| `path2_lean` (2 starts): both sets | **6.44–6.52** | **3.12–3.14** | equal to the same kernel |

- **Kernel: `lean`.** As fast as `round4` with half the loads in flight. The
  cheaper decode and rare rescaling both count; deeper loading does not. It gains
  about 1% on fresh prompts and 6% on cached turns.
- **40K to 1M tokens** (`r4_long_*`): `lean` is 1 to 1.5% faster than vLLM's
  attention, 10.46 s against 10.55 s at 1M. That one 1M prompt's score moved
  from 0.29 to 0.53, more than any of the 96; repeats are equal. Not examined.
- **Bug found.** Our metadata builder shared C++ symbols with vLLM's, so the
  second of the two to launch lacked its launch settings and failed. Renamed.
- **Batches of eight** change scores between identical runs (up to 0.28), so
  exactness is judged one at a time.

**Request path.** [`request_timeline.py`](request_timeline.py) (`STAMPS=1`) times
one request across client, API server and engine. Over the 96 text prompts,
0.65 s passes before the first graph and 0.14 s after the answer is ready; the
model takes 5.73 s. All changes below are exact.

- First set (`PATHWAY`), about 0.06 s: prefix hashes over packed ids (0.025 s);
  sampling settings and attention metadata after the launch (0.017 s); no sleeping
  threads for requests and answers, and a polled output event
  ([`engine_io.py`](engine_io.py)), which show no saving of their own.
- Second set (`PATHWAY2`): token ids packed once; Triton launches in 8.1 µs
  instead of 11.1 ([`triton_launch.py`](triton_launch.py), `launch_check`). Its
  timeline is 0.06 s shorter before the first graph, but the totals overlap the
  first set's. cProfile had shown five times the real launch cost.
- What is left is many small steps, no single large one.

**Where the GPU's time goes now** (`r4_trace`, six prompts, `round4`):
hyper-connections 23%, MoE about 21% (multiply 16%), Gated DeltaNet 18%, sparse
attention 17%, projections 15%.

**Result:** 183–186K tokens/s for text prompts, one at a time, against 180–182K
for round 3's stack on this host. The target needs 5.97 s, about 0.5 s less.

### What limits the hyper-connection kernels (2026-12-23)

From `r4_trace` and copies of the up + gate mix kernel with one part removed,
each launched alone at full clock (medians of 30, spread under 3 µs).

| Kernel, 28.7K tokens | Time | Memory traffic |
|---|---|---|
| Combine + norm, both blocks | 230 µs | 6.2 TB/s |
| Defer + norm | 147 µs | 5.6 TB/s |
| Down | 65 µs | 7.5 TB/s |
| Up + gate mix, for the NVFP4 projections | 128 µs | 3.1 TB/s |
| Up + gate mix, for the MoE | 150 µs | 2.7 TB/s |

Combine and down are near what memory allows (a plain copy ran at 6.2 to 6.9).
Only the up kernel, about a third of the step, has room:

| Up kernel, µs at 28.7K (12.3K) tokens | For projections | For the MoE |
|---|---|---|
| As it is | 130 (66) | 151 (76) |
| Without the NVFP4 stores | 124 (63) | 118 (61) |
| Without the sigmoid | 119 (58) | 140 (69) |
| Without the multiply | 123 (62) | 149 (73) |
| Without the sigmoid and the NVFP4 stores | 95 (49) | 94 (49) |

- **NVFP4 stores.** Each thread writes 8 bytes of values and 1 byte of scale by
  itself. Staging them in shared memory and storing whole blocks would keep the
  bytes: about 0.06 s over the 96 prompts at most.
- **Sigmoid.** Removing it too brings the ceiling to about 0.15 s; a real kernel
  still has to compute it, so less is reachable.
- **Writing the residual less often than every second sublayer** saves nothing:
  the extra block reads cancel the skipped writes (about 38 KB per token per
  sublayer either way).
- **Power.** Launched back to back, this kernel hits the 1,100 W cap and drops
  from 2,032 to about 1,300 MHz, so isolated timings need gaps between launches.
  On the server the clock averages 1,990 MHz (`r4_path2_lean_clocks`): 2% at most.

### After round 4 (2026-12-23): NVFP4 stores and the recurrence's switch point

Same Pod and stack as `path2_lean`; every arm ran on two server starts.

| Arm | Text prompts, one at a time | One-at-a-time scores |
|---|---|---|
| `path2_lean` | 6.44–6.52 s | the reference |
| `path2_lean_fp4store`: block-wise NVFP4 stores | 6.41–6.43 s | bit-identical |
| `path2_lean_cp2048`: both changes | **6.38–6.41 s** (186.5–187.2K tokens/s) | max diff 0.12 (0.19 multi-turn), no flips; repeats equal |

- **NVFP4 stores** (in [`csrc/hc_fp8.cu`](csrc/hc_fp8.cu)). The up kernel stages
  the tile's values and scales in shared memory, then stores values with TMA and
  a row's scales as one word. The wide tile gives up one of four load stages for
  the space. At 28.7K tokens: 151 to 134 µs before the MoE, 131 to 127 before
  the projections. Equal bytes at 16 lengths (1 to 28,744) in all three layouts.
- **Switch point** (`gdn_cp_from_2048`). vLLM runs the split (context-parallel)
  recurrence from 8,192 tokens. When a prefill saves a state checkpoint, the
  unsplit one is much slower: 362 against 186 µs at 7.7K tokens, 140 against 109
  at 2.6K. The 40 prompts between 2,112 and 8,192 tokens take 1.43 s, not 1.47.
  That is a third of what those timings predict; the likely reason, unchecked, is
  that most fresh prompts save none. The earlier test without prefix caching
  found no gain. The kernels differ by 0.3%, so scores move.
- **FlashInfer's Cake recurrence: dropped** ([`bench_gdn_cake.py`](bench_gdn_cake.py),
  same BF16 and FP32 precision). Its split kernel is 1.7 to 3.8 times slower than
  ours when it saves a checkpoint, and without one wins only at 4.2K tokens (125
  against 137 µs). Its unsplit kernel has no build for our call.
- **Not pursued:** NVFP4 hyper-connection streams (user). At most 0.15 s, they
  change scores, and we found nobody who has done it.

### ID check and cost (2026-12-23)

The whole stack with prefix caching off (user: the price comparison does not
use it), on the Pod above.

**ID** (`id_lean`; 3,012 rows, scored in-process, one sequence at a time):

| | BF16 merge | Adopted stack (2026-12-17) | This stack |
|---|---:|---:|---:|
| Macro pAUROC@20 | 0.9207 | 0.9241 | 0.9236 |
| Macro AUROC | 0.9812 | 0.9812 | 0.9815 |
| Brier | 0.0572 | 0.0577 | 0.0614 |
| Recall / FPR at 0.5 | 0.938 / 0.084 | 0.905 / 0.046 | 0.898 / 0.046 |
| Scoring seconds | 305 | 197.9 | **174.3** (193.8K tokens/s) |

Against the adopted stack, scores move by 0.027 on average (signed −0.011, max
0.46) and 51 decisions flip at 0.5 (31 down, 20 up). Against the BF16 merge:
mean 0.071 (signed −0.069), 151 flips (146 down, 5 up), mostly from the NVFP4
projections. The 16 repeated rows are identical. ID selected the seed, so this
is not a fresh test; OOD is not run. Fit thresholds on the stack that is deployed.

**Cost** (`price_lean`), by the
[v1 pricing decision](../../../docs/decisions/serving/price_release_models_on_the_released_stack.md):
the 96 trajectories over HTTP, one at a time, median of three passes.

| | GPU, on demand | Prompt tokens/s | USD per million prompt tokens |
|---|---|---:|---:|
| Gleipnir 4B | B200, $7.99/h | 204,673 | 0.0108 |
| Gleipnir 27B | B200, $7.99/h | 50,788 | 0.0437 |
| Gleipnir 2 35B, this stack | B300, $9.29/h | 187,657 (184,355–191,661) | **0.0138** |

- The 27B costs 3.2 times as much per token; the 4B costs 21% less.
- The trajectories have 1,194,381 tokens here and 1,193,325 for Gleipnir 1, so
  per-token and per-trajectory costs compare alike.
- The GPUs differ, and this stack has not run on a B200. The Gleipnir 1 rate is
  the one the decision fixed; Runpod charged $8.99/h for a B200 on 2026-12-08.
- **Prefix caching costs about 1.8%** (`caching_{off,on,on_b,off_b}`: one client,
  ten text passes per server start, run in that order). Off: median 6.30 and
  6.26 s (about 190K tokens/s, $0.0136 per million); on: 6.37 and 6.38 s
  (187.4K). By per-prompt medians, off saves 0.12 s, about 1.2 ms on each prompt,
  and is faster on all 96. Scores are identical. The table keeps the
  three-pass figure, measured as Gleipnir 1's was. An earlier reading of "no
  gain" compared passes from differently used servers.
- The first passes of the pricing run were slower (6.48, 6.36, 6.23 s) mostly
  through 10–20 ms stalls on a few prompts, cause unknown. No kernel compiled
  during the timed passes.

**Length sweep against Gleipnir 1, updated** (`r4_sweep_lean`; the protocol of the
2026-12-17 sweep, prefix caching off; figure from
[`plot_length_sweep.py`](plot_length_sweep.py)). Gleipnir 1 ran on a B200,
Gleipnir 2 on a B300; "17 Dec" is the adopted stack with split settling.
The project page's figure ([`plot_page_long_prompts.py`](plot_page_long_prompts.py)) uses a later sweep of image `2.0` on a B200.

| Tokens | Gleipnir 1 4B | Gleipnir 1 27B | 35B, 17 Dec | 35B, new kernels | Against 17 Dec |
|---:|---:|---:|---:|---:|---:|
| 256 | 10.3 ms | 16.7 ms | 11.4 ms | 17.3 ms | +52% |
| 1,024 | 10.7 ms | 26.3 ms | 16.0 ms | 16.7 ms | +4% |
| 4,096 | 26.3 ms | 77.7 ms | 29.5 ms | 28.4 ms | −4% |
| 16,384 | 73.6 ms | 313.8 ms | 91.0 ms | 79.5 ms | −13% |
| 32,768 | 157.3 ms | 668.4 ms | 181.8 ms | 155.9 ms | −14% |
| 65,536 | 375.7 ms | 1.52 s | 375.1 ms | 325.9 ms | −13% |
| 262,144 | 2.93 s | 10.71 s | 1.73 s | 1.55 s | −10% |
| 524,288 | 9.79 s | 34.68 s | 4.10 s | 3.74 s | −9% |
| 1,048,575 | 36.33 s | 125.90 s | 11.08 s | **10.35 s** | −7% |

- At 1M tokens the 35B is 3.5 times as fast as the 4B and 12 times as fast as the
  27B. It now matches the 4B from 32K tokens (was 64K) and peaks at 210K tokens/s
  at 32K.
- **The "Against 17 Dec" column compares two Pods**, so it is not the kernels'
  effect alone. Rerun on this Pod, the 17 Dec stack is about twice as slow on
  the shortest prompts as it was then, and the new stack beats it at every length
  tested (medians, ms):

  | Tokens | 17 Dec stack, its Pod | 17 Dec stack, this Pod | Same, 32K graph set | New stack, this Pod |
  |---:|---:|---:|---:|---:|
  | 256 | 11.4 | 21.3 | 20.6 | 17.3 |
  | 512 | 13.5 | 21.1 | 21.1 | 16.6 |
  | 1,024 | 16.0 | 21.2 | 20.6 | 16.7 |
  | 2,048 | 19.7 | 21.8 | 21.8 | 21.2 |
  | 4,096 | 29.5 | 32.1 | 31.9 | 28.4 |

  The graph set makes no difference, so the Pod does. The likely part is the CPU
  side, which limits prompts this short; that is not confirmed. Above 4,096 tokens
  the 17 Dec stack was not rerun here. Not pursued (user: 256-token traces are
  rare). Runs: `r4_short_adopted_16k`, `r4_short_adopted`, `r4_sweep_lean`.

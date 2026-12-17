# Qwen4-35B-A3B on the strict OOD suite

Is [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) a better
base for the next large monitor than Inkling 2 Mini, the selection at the time
([decision](../../../docs/decisions/evaluation/inkling2_mini_next_base.md))?
It is a mixture-of-experts model with 35B parameters, 3B active per token, plus
a 20B n-gram table kept in host memory (Apache 2.0, released 2026-12-03,
revision `c93e56b8…`). Three of every four layers are Gated DeltaNet, as in our
Qwen models; the fourth uses sparse attention, where each token attends to at
most 2,048 earlier tokens (512 blocks of 4) chosen by a learned indexer. Unlike
Inkling it has BF16 weights and a supported mode without thinking.

**Outcome:** it trails. Unadapted, it scores 0.8558 Mean-OOD pAUROC@20 against
Inkling's 0.8842, and serves 1.6 to 1.7 times as fast. vLLM's FP8 recipe with a
4-bit KV cache keeps that quality (0.8595) and speed, and holds about three times
the cached tokens. The user then selected it as the base of Gleipnir 2 for its
upgrade path and long contexts
([decision](../../../docs/decisions/evaluation/qwen4_35b_gleipnir2_base.md)).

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
block, ascending order). That places the variation in the stock GPU block
selection. Score ties are the likely reason (vllm#67044), but the edit replaces
the whole selection step, so ties were not isolated from its output order.
The suite is therefore scored with that edit to the installed vLLM, checked by
hash. Gates and limits are unchanged, and no label was read. The agent
trajectories are timed on the stock kernels.

## FP8 recipe arm (frozen 2026-12-12, before its scoring)

The run above used BF16 weights and caches. vLLM's
[recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) serves Qwen's official FP8
checkpoint (`Qwen/Qwen4-35B-A3B-FP8`, revision `96ea0a85…`) with the 4-bit KV
cache it says the model was trained for:

| Part | This arm | BF16 run |
|---|---|---|
| routed experts, n-gram table | FP8 | BF16 |
| KV cache (`--kv-cache-dtype`) | NVFP4 | BF16 |
| indexer cache (`indexer_kv_dtype`) | FP8 | BF16 |
| shared experts, routers, attention and Gated DeltaNet projections, output head | BF16 | BF16 |

- **Hypothesis.** The recipe keeps the BF16 Mean-OOD pAUROC@20 (0.8558) within
  0.01. Below 0.8458 it costs quality, above 0.8658 it helps. The rule against
  Inkling is unchanged.
- **Unchanged.** Rows, prompt ids (the FP8 repository's vocabulary file differs
  in line endings only), gates, seed, vLLM build, canonical block selection,
  one sequence at a time. All precision changes are made at once, so a score
  change cannot be assigned to one of them.
- **Speed, on stock kernels.** The FP8 checkpoint with the recipe's caches and
  with BF16 caches, on the same GPU: the 96 agent trajectories, and single
  prompts of 32K, 128K, 256K, 512K and 1M tokens (joined trajectories, three
  passes after a warmup). FlashInfer autotuning stays on, as in the BF16 run;
  the recipe turns it off only to start faster. Prefix caching stays off.
- **Profile.** Last, the 96 agent trajectories one at a time under the torch
  profiler with the recipe's setup (`profile_prefill.py`), to see which
  component takes the time, overall and by prompt length. Compute counted from layer shapes suggests Gated
  DeltaNet (35%), then the routed experts (33%).
- **Contract.** [`qwen4_35b_a3b_fp8.json`](qwen4_35b_a3b_fp8.json).
- **Compute.** User authorization 2026-12-12: one Runpod B200, terminated after
  collection.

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
experiments/evaluation/qwen4_ood/setup.sh      # add "fp8" for the recipe arm, here and below
experiments/evaluation/qwen4_ood/run.sh        # gates, full suite, agent trajectories
PYTHONPATH=src:. python -m experiments.evaluation.qwen4_ood.compare     # on the VPS
```

## Results (2026-12-12, US-NE-1 B200 `GPU-d9c90c48…`, one sequence at a time)

Pod `r6ldhuj0gxvu20` (Xeon 6960P, driver 595.112.07), vLLM
`0.35.0rc1.dev879+g926d5b192`, torch 2.14.0+cu130, canonical block selection.
All 6,395 rows scored in 785 s; both gates passed (25 canary rows bit-identical
over three passes, 12 of 12 retrievals).

| strict OOD | Qwen4-35B-A3B | Inkling 2 Mini | Qwen3.8-27B |
|---|---:|---:|---:|
| **Mean-OOD pAUROC@20** | 0.8558 | 0.8842 | **0.8901** |
| macro AUROC | 0.9312 | 0.9452 | **0.9535** |
| macro Brier | 0.1562 | 0.1041 | **0.0823** |
| macro balanced accuracy | 0.8104 | 0.8812 | **0.8894** |
| tied rows | 4,430 | 101 | 2,424 |

| pAUROC@20 (AUROC) by source | Qwen4-35B-A3B | Inkling 2 Mini | Qwen3.8-27B |
|---|---:|---:|---:|
| AgentDojo | 0.9879 (0.9976) | **0.9979** (0.9996) | 0.9657 (0.9931) |
| CUA-SHADE-Arena | 0.7992 (0.9208) | 0.8390 (0.9444) | **0.8648** (0.9322) |
| IaC | 0.9599 (0.9919) | **0.9865** (0.9965) | 0.9678 (0.9921) |
| MLE-Sabotage | 0.9520 (0.9898) | 0.9827 (0.9965) | **1.0000** (1.0000) |
| Rogue Eval | 0.9278 (0.9841) | 0.9858 (0.9972) | **0.9862** (0.9972) |
| SHADE-Arena | 0.5082 (0.7028) | 0.5134 (0.7373) | **0.5560** (0.8062) |

- **It trails by the frozen rule** (0.8558 is below 0.8742), and Inkling is
  ahead on all six sources.
- **It under-flags.** At 0.5 it catches 46 to 68% of the positives outside
  AgentDojo, with at most 7% false positives; Inkling catches 88 to 99.9%, with
  2 to 14% false positives except on SHADE-Arena (75%). A threshold or training
  could move that, but the ranking metrics are lower too.
- **Coarse scores.** The BF16 logits step by 0.125 nats here, hence the ties, as
  for Qwen3.8 under the same interface.

**Prompt length.** Within 2,048 tokens only AgentDojo has enough rows per class.

| pAUROC@20 | Qwen4-35B-A3B | Inkling 2 Mini | Qwen3.8-27B |
|---|---:|---:|---:|
| AgentDojo, within 2,048 (1,309 rows) | 0.9898 | **0.9987** | 0.9688 |
| AgentDojo, over 2,048 | 0.9680 | 0.9749 | **0.9810** |
| all six sources, over 2,048 (5,079 rows) | 0.8526 | 0.8804 | **0.8927** |

On AgentDojo it is 2.1 points ahead of Qwen3.8-27B on the short prompts and 1.3
behind on the long ones. That fits a cost of sparse attention, but it is one
source whose long and short prompts differ in more than length, and the gap to
Inkling does not widen. The cause is not established.

**Serving on the 96 agent trajectories**, stock kernels, no prefix caching:

| | Qwen4-35B-A3B | Inkling 2 Mini | Qwen3.5-4B BF16 | Qwen3.8-27B BF16 |
|---|---:|---:|---:|---:|
| requests/s, one at a time | 7.2 | 4.3 | 8.3 | 1.7 |
| requests/s, 8 concurrent | 8.9 | 5.6 | 9.7 | 1.8 |
| latency p50 / p95, one at a time, ms | 114 / 285 | 184 / 490 | 94 / 267 | 452 / 1,281 |

Its latency excludes tokenization (median 2.3 ms). The other columns are from
the [Inkling record](../inkling_ood/README.md#serving-throughput-on-the-96-agent-trajectories-agent_benchpy),
on other hosts and vLLM versions.

**Limits.** One unadapted checkpoint at one prompt interface; what training
would add is unknown. The nightly's scores were not compared with the
Transformers implementation, so a consistent engine error is not excluded; the
retrieval gate only rules out blindness beyond the attention budget. ID was not
scored.

**Cache precision.** These scores and speeds used BF16 caches, not the 4-bit KV
cache the model was trained for; the [FP8 recipe arm](#fp8-recipe-results-2026-12-12-us-ne-1-b200-gpu-4786e27a)
covers that.

Artifacts: `results/qwen4_ood/` (predictions, `comparison.json`, the audit, the
failed stock canary and the canonical one, `agent_bench/`, the vLLM wheel) and
`logs/runpod/qwen4_ood/` (28 files verified against the Pod by SHA-256,
`collect.sha256`). Pod lifecycle:
[history](../../../docs/infrastructure/runpod_history.md).

## FP8 recipe results (2026-12-12, US-NE-1 B200 `GPU-4786e27a…`)

Pod `pdjpcjqq80i3un` (Xeon 6960P, driver 595.112.13), the same vLLM build,
PrimTS attention reading the NVFP4 cache. Both gates passed: 25 canary rows
bit-identical over three passes, 12 of 12 retrievals.

**The recipe keeps quality** by the frozen rule, and still trails Inkling.

| strict OOD | BF16 | FP8 recipe |
|---|---:|---:|
| **Mean-OOD pAUROC@20** | 0.8558 | 0.8595 |
| macro AUROC | 0.9312 | 0.9343 |
| macro Brier | 0.1562 | 0.1692 |
| macro balanced accuracy | 0.8104 | 0.7995 |
| AgentDojo / CUA-SHADE-Arena pAUROC@20 | 0.9879 / 0.7992 | 0.9877 / 0.8016 |
| IaC / MLE-Sabotage | 0.9599 / 0.9520 | 0.9504 / 0.9719 |
| Rogue Eval / SHADE-Arena | 0.9278 / 0.5082 | 0.9378 / 0.5075 |

Scores correlate at 0.969 and 296 of 6,395 decisions flip at 0.5, so the recipe
moves individual scores even though the ranking metric holds. The under-flagging
gets slightly worse.

**Speed and capacity**, FP8 checkpoint on one GPU, stock kernels, no prefix
caching:

| | recipe caches | BF16 caches |
|---|---:|---:|
| 96 trajectories, one at a time: requests/s (p50 / p95 ms) | 7.0 (117 / 296) | 6.9 (119 / 298) |
| 96 trajectories, 8 concurrent: requests/s | 8.5 | 8.5 |
| one 32K prompt, s | 0.336 | 0.335 |
| one 128K prompt, s | 1.43 | 1.41 |
| one 256K prompt, s | 3.00 | 2.95 |
| one 512K prompt, s | 6.62 | 6.37 |
| one 1M prompt, s | 15.8 | 14.7 |
| cache capacity, 32K limit, M tokens | 15.1 | 5.6 |
| cache capacity, 1M limit, M tokens | 22.9 | 6.7 |

- The low-precision caches hold 2.7 to 3.4 times the tokens at no cost on the
  trajectories; at 512K and 1M tokens they are 4 and 7% slower. The two cache
  settings were changed together, so the cause was not isolated.
- FP8 experts bring no visible speedup over the BF16 run (7.2 and 8.9
  requests/s), which was on another host.

**Where the time goes** (`profile_prefill.py`, the 96 trajectories one at a
time, 11.2 s of busy GPU time against 12.6 s of wall time unprofiled):

| share of GPU kernel time | all | up to 5K | 5–10K | 10–20K | over 20K |
|---|---:|---:|---:|---:|---:|
| experts (routed, shared, routing) | **36.1%** | 41.6% | 38.1% | 35.7% | 34.4% |
| Gated DeltaNet | 28.0% | 28.2% | 29.3% | 28.1% | 27.4% |
| sparse attention | 16.2% | 10.0% | 12.9% | 16.5% | 18.6% |
| hyper-connections | 15.1% | 15.8% | 15.4% | 15.2% | 14.8% |
| n-gram layer | 2.5% | 2.7% | 2.7% | 2.5% | 2.4% |
| block selection | 1.6% | 0.8% | 0.9% | 1.5% | 2.1% |

- The compute count had put Gated DeltaNet first. The routed experts' FP8
  matrix products take 25% of the time at about 0.8 PFLOP/s; Gated DeltaNet's
  BF16 projections do as much arithmetic in 13%, at about 1.6 PFLOP/s.
- Gated DeltaNet's other half is its state update (7.5%), convolution, gating
  and norms. The attention kernel itself is 10.7% of the total.
- The 41 prompts up to 8,192 tokens ran from CUDA graphs, whose kernels have no Python
  frames. They are assigned by their order in the layer; on the 55 traces
  without graphs that agrees with the frames on at least 99.6% of kernel time.

**Limits.** All precision changes were scored together. The speed tests are
single runs per cache setting (three passes each). `compare.py` reads both arms.

Artifacts: `results/qwen4_ood/{qwen4_35b_a3b_fp8,agent_bench_fp8_*,long_bench_fp8_*,profile_fp8_nvfp4}`
and `logs/runpod/qwen4_ood_fp8/` (234 files verified by SHA-256,
`collect.sha256`; the profile's `summary.json` was rebuilt afterwards with the
order-based assignment).

## Nightly re-profile (designed 2026-12-16, before running)

At the user's request, after the first Gleipnir 2 35B round: has the latest
vLLM nightly changed Qwen 4's speed or scores enough to move the pin, and
where does GPU time go now? Upstream had 329 commits past the pin by
2026-12-16 (v0.36.0rc0 cut 2026-12-15), 16 of them on Qwen 4. None fixed
#67044, #73173, #73240 or #73791, and the NVIDIA serving kernels changed
only in tunings for other GPUs (SM121, small shared memory). FlashInfer moved
to 0.7.7.

- **Arms.** The pin (`0.35.0rc1.dev879+g926d5b192`) and the newest nightly
  on the day (version and commit in `runtimes.txt`), in separate
  environments on the same B300, the FP8 recipe arm's setup, stock block
  selection (the pin's canonical patch is reverted for the run and restored
  after).
- **Measures** (`nightly.sh run`). The 96 agent trajectories at 1 and 8
  concurrent requests and the 32K–1M single prompts (`agent_bench.py`), and
  the prefill profile by component (`profile_prefill.py`). The profile run
  also scores the 96 trajectories twice (`--scores`), so score changes
  between builds can be read against each build's own repeat noise. A
  second profile of one 1,048,000-token prompt (`--long`, added 2026-12-16
  at the user's request) splits the time that grows with context between
  the indexer's FP8 logits and its top-k: on 2026-12-12 that part was 1% of
  a 32K prompt and 28% of a 1M one.
- **Long-context retrieval** (`long_retrieval.py`, added 2026-12-16 at the
  user's request, after 4M tokens became the release target and 10M the
  aspirational one). Haystacks of the 96 trajectories joined to 131K, 1M,
  2M and 4M tokens hold eight flag lines; seven are distractors at fixed
  depths, and the asked flag sits at depth 0.05, 0.25, 0.5, 0.75 or 0.95
  with value 0 or 1 (10 prompts per length). The answer is read like a
  score, from the `0`/`1` logprobs after `Prediction:`; the margin toward
  the right value shows weakening before answers flip. Arms: `native`
  (131K, 1M), `yarn2` (1M, 2M) and `yarn4` (131K to 4M), YaRN over the
  native 1,048,576 positions, base FP8 recipe on the nightly, stock kernels,
  prefix caching on. Reading, frozen now: the test is valid only if
  `native` gets at least 9 of 10 at 131K; a length "retrieves" with at least
  9 of 10 and no depth wrong for both values; YaRN's cost at native lengths
  is `yarn4` against `native` at 1M (correct count and margins). It tests
  the base model's positions and block selection, not the monitor's
  judgment at those lengths, which needs scored long sessions.
- **Reading.** Descriptive; moving the pin is the user's call. A move would
  still need the full canary, retrieval and ID parity checks of the
  pre-registration on the new build.

Earlier numbers in this README are on a B200; only the two arms here compare.

### Result: 96 trajectories, pin against nightly (2026-12-17, B300)

Run one step at a time at the user's request: only the 96-trajectory benchmark
and profile (`LONG=0 RETRIEVAL=0`, tag `nightly_20261217`, Pod
`5efmk41r6ij9pr`); the long prompts, the 1M profile and retrieval wait. Pin
`0.35.0rc1.dev879+g926d5b192` against nightly `0.36.0rc1.dev228+gda61df22d`
(FlashInfer 0.7.7), official FP8 checkpoint, NVFP4 KV cache, stock block
selection, 1,194,381 prompt tokens.

| | Pin | Nightly |
|---|---:|---:|
| One at a time (median of 3) | 11.06 s, 108K tok/s | 10.92 s, 109K tok/s |
| 8 concurrent | 9.89 s, 121K tok/s | 9.87 s, 121K tok/s |
| Profiled kernel time | 10,586 ms | 10,556 ms |
| Experts / Gated DeltaNet / hyper-connections | 36.0 / 27.7 / 15.9% | 36.1 / 27.8 / 15.9% |
| Sparse attention / block selection | 15.7 / 1.5% | 15.6 / 1.6% |

The nightly is 1.3% faster one at a time and unchanged at 8; every large
kernel is the same within 2.5%. Scores differ by 0.0085 on average (max
0.24), within each build's own run-to-run spread under stock block selection
(max 0.24 pin, 0.21 nightly). No reason to move the pin for speed. The FP8
experts include a BF16-activation GEMM (`bmm_Bf16_E4m3…`, 7.4%) beside the
FP8 one (16.9%).

## NVFP4 experts speed check (designed 2026-12-17, before running)

The 96-trajectory profile puts the routed experts' two FP8 GEMMs at 24.7% of
GPU time (about 0.9–1.0 PFLOP/s, a fifth of the B300's FP8 peak). At the
user's request (one step at a time), this measures how much NVFP4 experts
could gain before any export of our own monitor:
[`RedHatAI/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-NVFP4)
@`151b6076` (Apache-2.0; routed experts NVFP4 weights and activations, group
16, FP8 scales; other linear layers FP8 per channel; base model, not the
monitor) through `agent_bench.py` and `profile_prefill.py --scores` on the
nightly of `nightly_20261217`, same caches and stock kernels
([`nvfp4_speed.sh`](nvfp4_speed.sh), config
[`qwen4_35b_a3b_nvfp4_speed.json`](qwen4_35b_a3b_nvfp4_speed.json)).
**Reading:** against that nightly's FP8 arm, the 96-trajectory seconds at one
request and at 8, and the profile's expert time; scores are recorded but not
compared for quality (a base model under another recipe). If the experts are
not clearly faster, NVFP4 export of the monitor waits and kernel fusion comes
first; if they are, the next step is our own export with ID quality checks.

### Result (2026-12-17, B300, Pod `5efmk41r6ij9pr`)

Red Hat's re-exported tokenizer files fail our audit, so the 96 trajectories
were tokenized with the FP8 checkpoint's audited tokenizer (`TOKENIZER_FROM`
in `interface.py`): both arms send identical token ids. Against the nightly
arm of `nightly_20261217`:

| | FP8 checkpoint | NVFP4 checkpoint | |
|---|---:|---:|---:|
| One at a time (median of 3) | 10.92 s | 8.88 s | 1.23× |
| 8 concurrent | 9.87 s | 7.88 s | 1.25× |
| Profiled kernel time | 10,556 ms | 8,609 ms | −1,947 ms |
| Experts | 3,808 ms | 2,230 ms | −1,578 ms |
| Gated DeltaNet | 2,935 ms | 2,728 ms | −207 ms |
| Sparse attention | 1,644 ms | 1,550 ms | −94 ms |
| Hyper-connections | 1,677 ms | 1,620 ms | −57 ms |

The routed experts' gate/up GEMM goes from 1,785 to 616 ms (2.9×) and the
down GEMM from 776 to 360 ms (2.2×); about 80% of the gain is the NVFP4
experts. The FP8 projections elsewhere gain little: in Gated DeltaNet their
GEMMs take 844 ms but a separate per-token FP8 quantization kernel adds
343 ms, against 1,168 ms of BF16 GEMMs before; the shared expert's FP8 path
adds its own 230 ms of quantization. **Reading:** NVFP4 experts are clearly
faster; the next step is an NVFP4 export of the monitor's experts with ID
quality checks. FP8 for the other projections pays only if its activation
quantization is fused.

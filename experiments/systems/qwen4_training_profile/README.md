# Qwen4-35B-A3B training: profile and speed-up

Status: completed (round 1 2026-12-14; rounds 2 and 3 2026-12-15). One
Runpod B200 per round (user authorization 2026-12-14: profile the Qwen 4
training loop, then cut end-to-end training time, testing each kernel or
component change in isolation before a ten-update run; autonomous; extended
that evening by eight hours with a 30% MFU goal). Plan and levers:
[optimization notes](../../../docs/plans/qwen4_training_optimization.md).

## Question

Where does a Qwen 4 packed LoRA update spend its 30 s, and how far can the
recipe's end-to-end training time come down without changing what it computes?

## Baseline

The bring-up's selected arm, `runs-fla-tilelang`
([record](../qwen4_training_bringup/README.md#gpu-results-2026-12-13-pod-1k90lbhohmi8rl)):
the 4B packed benchmark's 320 rows in ten updates of 32 rows (about 132K
tokens each, 75 packs of up to 16,384 tokens), FLA for Gated DeltaNet, ART's
TileLang QSA kernel, PEFT's expert weight delta (rank 8), dense rank 128, every
decoder layer checkpointed. It took 29.97 s per update (mean of updates
2–10) and 298.4 s of train runtime on Pod `1k90lbhohmi8rl`. The baseline is
rerun on this Pod for a matched comparison.

## Method

- [`run.py`](run.py) starts jobs from that arm, changing only what `--set`
  names, through [`launch.py`](launch.py), which runs the unchanged trainer.
- **Resident worker** ([`worker.py`](worker.py)): `run.py worker` builds the
  trainer as for a real run, records the ten logical batches without training
  (the step returns a zero loss, so no update happens), then serves profiling
  snippets against the loaded model. This follows the standing preference for
  a resident worker when iterating on training-stack speed.
- **Profiles** ([`tools.py`](tools.py)): synchronized update timings with
  allocator counters; kernel-level profiles of a 16K pack of medium rows, the
  longest single row and a pack of short rows, with GPU time split by kernel
  category and by module range (forward and checkpoint recompute); isolated
  forward and backward timings of every part of a Gated DeltaNet, QSA and
  per-layer-embedding layer on captured real inputs.

- **Patches** ([`patches.py`](patches.py)): each candidate change as an
  installable patch, named in `GLEIPNIR_QWEN4_PATCHES` for a run. Kept changes
  move into the recipe as `student.training` options
  ([`qwen4_speed.py`](../../../src/gleipnir/training/backends/qwen4_speed.py),
  `qsa_attention_backend: flex_tilelang`, `expert_lora_application:
  fused_activations`); the kernels live in `src/gleipnir/kernels/`
  (`qwen4_indexer`, `qwen4_experts`, `flex_qsa`) and the patches import them.

## Changes and selection

Each change is first checked in isolation on the worker: outputs and input/
parameter gradients against the replaced path (finite, cross-sequence input
gradients exactly zero where packing is involved, FP32-relative error no worse
than the replaced path's by more than 1.5× + 1e-3), and its isolated timing.
A change that passes goes into a ten-update run on the same 320 rows and is
kept if the run completes with finite gradients, losses within the bring-up's
band (0.26–0.30 by half), and a lower train runtime than the arm before it.
Changes that alter the computed model (routing, precision of frozen weights,
dropping work that affects the loss) are out of scope unless recorded
separately as such.

Per-step gradient parity cannot arbitrate between arms: the MoE amplifies a
2e-3 relative change at layer 3 to 0.24 in the logits, and two repeats of the
unchanged step already differ by 0.75% in gradient L2 (nondeterministic
backward). Isolated checks therefore compare each replaced component against
an FP32 (or FP64) reference of the same computation, where both paths are
deterministic. Passing them does not clear a kernel for release training:
Gleipnir 1's BF16/FA4 cell passed its parity receipts and still lost 4.2 ID
and 3.4 OOD macro pAUROC@20 against three SDPA seeds
([factorial](../../teachers/teacher_precision_factorial/README.md),
[decision](../../../docs/decisions/systems/b200_bf16_sdpa_training_default.md)),
never explained. An attention-kernel change (Flex QSA) or a change of
residual-stream precision therefore needs a trained-and-evaluated comparison
before it enters a release recipe; this experiment only measures speed and
component accuracy.

**Stop** on out-of-memory in the ten-update runs, nonfinite or missing
gradients, a kernel fallback, or when the remaining levers would each save
under 3% of an update.

## Results

Pod `9d7knn1ltroos8` (B200, US-NC-2), image `gleipnir-serve:1.3`, torch
2.14.1+cu130, Transformers 5.27.1, PEFT 0.22.0, FLA 0.5.2. Receipts:
`results/qwen4_training_profile/` (`profile/`, `checks/`, `runs/`); logs:
`logs/runpod/qwen4_training_profile/`. Compiler caches after the runs (the bring-up
archive's contents plus this round's Triton, TileLang and Inductor entries):
`research/gleipnir/.runpod/caches/qwen4-train-b200-kernels-2026-12-14.tar.zst`
(sha256 `5de40c6a…`), a drop-in for `/root/kernels.tar.zst` in
[`setup_gpu.sh`](setup_gpu.sh).

**Profile** (one 16K pack of 14 rows, forward + recompute + backward, GPU
time by kernel category). Of 3.67 s, 1.24 s went to copies and casts (PEFT's
expert weight delta for all 256 experts, the frozen experts' weight gradient,
FP32 stream casts), 0.65 s to dense GEMMs, 0.59 s to TileLang QSA, 0.42 s to
elementwise work and 0.26 s to FLA; by module, QSA attention 0.77 s, the
routed experts 0.45 s, the QSA indexer 0.44 s (BF16 scores, a full sort, and
a second run in the recompute), the hyper-connections 0.35 s. The grouped
expert GEMMs themselves were 1 ms. 33,428 kernel launches.

**Changes, each checked in isolation** (relative error against an FP32
reference of the same computation, `checks/`):

| Change | Isolated check | 16K pack |
| --- | --- | --- |
| Compiled hyper-connections (token count dynamic, layers still checkpointed) | closer to FP64 than eager on every output (mixed 1.9e-3 vs 2.4e-3, dx 2.6e-4 vs 4.0e-4); 9.7 → 4.6 ms fwd+bwd | 3.61 → 2.93 s |
| Fused FP32 indexer scores, exact top-k, route replay in the recompute | top-k equal to a stable sort with ties and −inf; selects the FP32 reference's set in 100% of rows (BF16 einsum: 90%); 22.9 → 9.1 ms | with HC: 3.08 → 2.55 s |
| BF16 residual stream (model change, below) | — | 2.55 → 2.44 s |
| Fused expert LoRA (no frozen-weight gradient, Triton unsort/combine) | out 4.8e-3, dx 5.3e-3 vs weight delta 5.2e-3, 6.5e-3; 11.2 → 7.5 ms fwd+bwd | 2.44 → 2.08 s |
| Flex QSA over a block-sparse selection mask, per call against TileLang by cost | out, dq, dk, dv equal to TileLang's error to 3 digits; 16K pack 50.5 → 18.4 ms; 29K row 94.6 → 332.6 ms, so that call stays on TileLang | 2.08 → 1.71 s |

Splitting one call between Flex and TileLang by tile was slower (34.6 ms vs
19.4 ms all Flex) because TileLang's cost is mostly per call. Not kept: storing
some layers instead of checkpointing them (+3.6 GiB per layer at 16K, +6 GiB
at 29K, about 15 ms saved each).

**Ten-update runs** (320 rows; train runtime; losses are the trainer's means
over updates 1–5 and 6–10):

| Run | Options | Runtime | Steady s/update | Losses | Peak GiB |
| --- | --- | --- | --- | --- | --- |
| `base10` | bring-up arm | 298.8 s | 29.33 | 0.286, 0.275 | 159.9 |
| `base10r` | repeat | 298.0 s | 29.30 | 0.292, 0.269 | — |
| `fast10` | all but BF16 stream, cold caches | 233.5 s | 20.99 | 0.298, 0.274 | — |
| `fast10warm` | same, warm caches | 184.3 s | 17.72 | 0.279, 0.275 | — |
| `fastbf10` | + BF16 stream | 177.3 s | 17.25 | 0.304, 0.264 | 142.1 |
| `fastbf10r` | repeat | 177.0 s | 17.20 | 0.305, 0.262 | — |
| `lib10` | the same options from `src/` (no patches), cold caches | 176.9 s | 17.21 | 0.306, 0.264 | 142.1 |
| `lib10warm` | repeat, warm caches | 177.2 s | 17.21 | 0.307, 0.274 | — |

Train runtime falls 41% (298.4 → 176.9 s), steady updates from 29.3 to 17.2 s.
`fast10` paid two 26 s compile stalls that warm caches remove; in `lib10` the
startup preflights compile everything, so even cold caches cost nothing during
training. The packing preflight passed in every run (cross-sequence gradients
0.0); the recompiles logged in `fast10warm` all occur during startup.

**Losses.** The four FP32-stream runs spread 0.279–0.298 over the first half
and 0.269–0.275 over the second. All four BF16-stream runs sit at 0.304–0.307
over the first half, a reproducible +0.016 just outside the band set
beforehand, and at 0.262–0.274 over the second, overlapping the FP32 runs.
That pattern fits a higher starting loss more than slower learning, but the
trainer logs only these half means, so it cannot be split into the two. A BF16 stream computes a different
model (the one serving computes, which runs without autocast), so under this
experiment's rule it is a model change, adopted by the user on 2026-12-14
([decision](../../../docs/decisions/systems/qwen4_training_speed_recipe.md)),
and it is not cleared by these runs. Neither is Flex QSA: both need the
trained-and-evaluated comparison above before a release run.

**Where the 17 s goes now** (16K pack, 2.10 s before Flex): TileLang QSA
0.59 s, copies and casts 0.42 s, FLA 0.30 s, GEMMs 0.26 s, elementwise 0.21 s.
Next levers: the remaining copies (LoRA input casts, FP32 master
reads), FLA's Gated DeltaNet, launch overhead on packs of short rows, and the
n-gram table and last-layer trim from the
[plan](../../../docs/plans/qwen4_training_optimization.md).

## Rounds 2 and 3

Pod `p8z1ecn1zgpuop` (B200, US-NE-1, image `gleipnir-serve:1.3` with the
lock's train stack: torch 2.14.1+cu130, Transformers 5.27.1, flash-attn-4
4.0.0b43, cuDNN frontend 1.35.1), 2026-12-14 20:05 to 2026-12-15 UTC, under the
same authorization, rows, method and keep rule. Receipts:
`results/qwen4_training_profile/{round2,round3}/` and `runs/r2*`, `runs/r3*`.
The round-1 recipe ran slower on this Pod (`r2base10`, 21.6 s per steady
update against 17.2 s), so the comparisons below stay within it.

**Kept**, each checked in isolation first (error against an FP32 or FP64
reference of the same computation; timings at 16K tokens unless named):

| Option | Change | Isolated check |
| --- | --- | --- |
| `dense_lora: fused` | one autograd function per PEFT `Linear` on BF16 activations (BF16 copies of the FP32 masters, split-K weight gradients) | output and input-gradient error at or below PEFT's on every projection |
| `gated_norm: compiled` | Gated DeltaNet's output norm compiled | error 1.7e-3 vs eager 2.8e-3; 2.24 → 1.22 ms fwd+bwd |
| `qsa_attention_backend: fa4` | QSA on FlashAttention 4 with a bit-packed selection mask, adapted from NeMo AutoModel's `fa4_qsa`; the mask built with one atomic OR per selected key | out 1.8e-3, dq 6.3e-3 (Flex 1.7e-3, 6.0e-3); 18.6 → 8.7 ms fwd+bwd; mask 3.9 → 0.17 ms |
| `gated_delta_kernel: cudnn` | cuDNN's Gated DeltaNet forward and backward (varlen) through its FLA shim | errors at or below FLA's; 5.1 → 2.9 ms, 29K row 10.6 → 3.7 ms |
| `expert_lora_application: fused_concat` | the rank-8 expert LoRA folded into the frozen experts' GEMMs by concatenation along K | out 3.8e-3 vs 4.8e-3 (`fused_activations`); 5.6 → 4.6 ms fwd+bwd per layer |
| `stored_layers: true` | before each pack, keep the activations of as many layers as predicted memory allows ([`qwen4_memory.py`](../../../src/gleipnir/training/backends/qwen4_memory.py)); stored layers' experts save a quarter of their activations | the same step as full checkpointing (CPU test); about 9 ms saved per stored layer |
| `ngram_table: host` | the 38 GiB n-gram table in pinned host memory; a GPU kernel gathers the rows a pack needs | exact; 46.5 → 2.0 ms (Transformers' host path synchronizes) |
| exact top-k set (fused indexer, FA4 only) | per query, the budget-th largest score found bit by bit inside its valid group range, ties to the earliest group; returns the stable sort's set in index order, which is all FA4's bit table needs | equal sets on every packing pattern tried; selection 5.0 → 1.3–2.1 ms per QSA layer |
| `gated_delta_conv: split` | Dao's causal convolution per query, key and value slice: contiguous outputs for the GDN kernel (no copies), slice gradients written into one buffer (no `cat`) | outputs and all gradients bit-identical; a GDN layer 8.9 → 7.0 ms fwd+bwd |
| packed-start scan over `[B, T]`; readout rows padded to 64 | Transformers' `[B, T, 1]` `cummax` ran the outer-dimension scan; cuBLAS ran the head's 14-row input-gradient GEMM slowly | exact; about 1 ms and 5.3 ms per pack |
| `rms_norm: compiled`, `rotary: compiled` | the remaining eager norms (QSA, indexer, per-layer embedding) and rotary embedding | norm error equal to eager; rotary closer to FP64 (9.3e-4 vs 1.2e-3); pack 0.738 → 0.674 s |

**Not kept:** FlashQLA for Gated DeltaNet (`r2qlaw` 149.9 s against 148.7 s;
its TileLang kernels compile per pack length); quack's grouped GEMMs (no
faster than torch's); a fused router kernel (1.82 vs 1.77 ms); apache-tvm-ffi
0.1.16 (cuDNN's C++ launcher falls back to Python on 0.1.11 and 0.1.16 alike,
and the version change voids cuDNN's compiled-plan cache);
`hyper_connections: autotuned` (`r3hat`, 88 s of compile in update 1, steady
9.1 s); two fused hyper-connection read kernels (products inside Triton: 3.1 ms
fwd+bwd; cuBLAS products with fused elementwise kernels: about 1.25 ms of GPU
time; Inductor's compiled read takes 0.94 ms and is close to memory-bound);
checkpointing the two hyper-connection reads in stored layers (−32 KB per
token per layer, 20 instead of 16 layers stored on the longest row, no faster).

**Ten-update runs** (train runtime; steady = the trainer's mean of updates 3–10; losses are
the trainer's means over updates 1–5 and 6–10; `w` = repeat with warm caches):

| Run | Options (each adds to the row above unless noted) | Runtime | Steady s/update | Losses | Peak GiB |
| --- | --- | --- | --- | --- | --- |
| `r2base10` | round 1's selection (`lib10`) | 238.3 s | 21.60 | 0.293, 0.261 | 132.1 |
| `r2fast10w` | `dense_lora: fused`, `gated_norm: compiled` | 148.7 s | 14.55 | 0.293, 0.276 | 131.7 |
| `r2qlaw` | FlashQLA GDN instead (not kept) | 149.9 s | 15.73 | 0.295, 0.280 | — |
| `r2fa4w` | `qsa_attention_backend: fa4` | 117.6 s | 11.46 | 0.297, 0.258 | 132.2 |
| `r3gdnw` | `gated_delta_kernel: cudnn` | 109.1 s | 10.01 | 0.296, 0.280 | 132.2 |
| `r3cat` | `expert_lora_application: fused_concat` | 101.7 s | 9.82 | 0.317, 0.273 | 132.4 |
| `r3all3` | + stored layers, n-gram table on Transformers' host path | 142.8 s | 8.95 | 0.304, 0.278 | 130.6 |
| `r3h` | `ngram_table: host`, `stored_layers: true` | 80.9 s | 7.82 | 0.298, 0.266 | 162.1 |
| `r3hw` | repeat | 84.0 s | 8.18 | 0.295, 0.283 | 162.1 |
| `r3hat` | `hyper_connections: autotuned` (not kept) | 174.8 s | 9.11 | 0.300, 0.264 | — |
| `r3k` | exact top-k set, 2D scan, padded readout | 79.5 s | 7.71 | 0.311, 0.263 | 162.1 |
| `r3kw` | repeat | 78.4 s | 7.38 | 0.297, 0.262 | 162.1 |
| `r3n`, `r3nw` | `rms_norm`, `rotary: compiled` (not kept) | 79.3, 79.4 s | 7.69, 7.30 | 0.286–0.290, 0.272–0.277 | — |
| `r3o`, `r3ow` | `stored_layers.reserve_gib: 5` (not kept) | 84.1, 75.6 s | 7.72, 7.22 | 0.302–0.303, 0.268–0.271 | — |
| `r3kx1`, `r3kx2` | repeats of `r3k`, alternating with the next row | 82.7, 77.7 s | 7.86, 7.27 | 0.297–0.305, 0.261–0.269 | — |
| `r3p`, `r3pw2`, `r3px1`, `r3px2` | `gated_delta_conv: split` | 81.5, 77.2, 79.6, 79.4 s | 7.71, 7.29, 7.53, 7.40 | 0.298–0.304, 0.262–0.269 | 162.1 |

Over four repeats each, the split convolution's runs average 79.4 s against
79.6 s and its packs 73.2 s against 74.6 s (−1.9%; the packs' own time, from
the microbatching records). It is bit-identical to Transformers' forward
(`round3/split_conv_check.json`: outputs and every gradient equal; a GDN layer
8.9 → 7.0 ms forward and backward), so it is kept on the lower mean runtime.
The selected recipe (round-3 options plus `gated_delta_conv: split`) runs ten
updates in 79 s, 7.5 s per steady update, about 14% MFU at 6 × 3B active
parameters per token.

`r3m`/`r3mw` (91.6, 88.8 s; not in the table) ran the compiled norms before
they were split into two functions: one function served every norm call site,
hit Dynamo's recompile limit and fell back to eager. Off-pack stalls of 1–4 s
(update time beyond the packs' own time, with no OOM or retry recorded) appear
in several arms (`r3o`, `r3p`), so single repeats now vary by up to 8 s
(`r3o` 84.1 s, `r3ow` 75.6 s), more than the 1–2% effects left to test; a
`du` and archive listing on the Pod during `r3pw` (139 s) slowed its kernel
loading, and that run was repeated as `r3pw2`.

**Losses.** Updates 1–5 sit at 0.286–0.317 and 6–10 at 0.258–0.283 across
rounds 2 and 3, against 0.304–0.307 and 0.262–0.274 for round 1's BF16-stream
runs. Repeats of identical code differ by up to 0.014 (first half, `r3k` and
`r3kw`) and 0.017 (second half, `r3h` and `r3hw`), so the band cannot separate
changes of that size. Round 2's three FA4 runs had the lowest second halves
(0.256–0.259); round 3's FA4 runs spread over 0.257–0.283, so FA4 shows no
consistent shift in this benchmark. FA4 QSA, cuDNN GDN and the BF16 stream
still need the trained-and-evaluated comparison above before a release run.

**Where a 16K pack's 0.70 s goes now** (`round3/r3k_16k.*`; all 40 layers
stored, 15,920 launches, 0.727 s wall): dense GEMMs 0.17 s (about 78% of BF16
peak), the expert grouped GEMMs 0.14 s (30–50%: torch's CUTLASS grouped kernel
reaches 31–52% on these shapes even with uniform routing), the four-stream
hyper-connections about 0.10 s (Inductor's compiled read is close to
memory-bound), copies and casts 0.11 s, the experts' Triton gather, gate and
combine kernels about 0.05 s, GDN and its convolution 0.05 s, FA4 0.03 s, the
router's top-k 0.014 s. Rows longer than 16K tokens are 54% of the benchmark's
tokens and keep only 16–26 layers' activations; a stored layer keeps about
165 KB per token, a third of it the two hyper-connection reads' input and
normalized copy.

**Next levers:** MXFP8 for the expert and dense GEMMs as an option with its
own quality check (torch 2.14's rowwise FP8 grouped GEMM has no SM100 kernel;
its MXFP8 grouped GEMM needs per-group 128-row scale layouts, which torchao's
MXFP8 MoE training path builds; torchao is not in the lock); a faster BF16
grouped GEMM; the expert LoRA's rank-8 products (13 ms per pack as N=8 grouped
GEMMs, a few ms as dense ones over all experts); and activation memory per
stored layer for long rows. Comparisons of 1–2% effects need three or more
repeats per arm. Arm launchers and the comparison helpers are with the
logs on the box (`logs/runpod/qwen4_training_profile/arm_scripts/`); compiler
caches for this stack are `.runpod/caches/qwen4-train-b200-kernels-2026-12-15.tar.zst`.

## Round 4 (2026-12-15): SonicMoE, host and stalls

User instruction 2026-12-15 (morning): optimize again, SonicMoE first; keep
the Pod for further work. Receipts in `results/qwen4_training_profile/round4/`.

**SonicMoE.** Its kernels (frozen weights, no LoRA) are 2.5× faster on the GPU
than our expert path (16K pack 1.85 against 4.7 ms per layer; captured
routing, `sonic_captured.json`), but our per-expert LoRA cannot enter its
fused gather and SwiGLU epilogues without new kernels. Its QuACK grouped
GEMMs, used as a drop-in for `torch._grouped_mm` in the concatenated expert
LoRA (`expert_gemm: quack`), give the same bits and cut the expert GEMMs by
20% inside a pack (16K: 143 → 112 ms; 28.7K row: 244 → 195 ms;
`r4_*_{torch,quack}.kernels.json`), which is 2-5% of a pack. QuACK's
autotuner tunes for every new shape (2.7-5 s each), so each GEMM shape is
tuned once per power-of-two size bucket and the choice kept in the kernel
cache (3.5 min once per machine). Ten-update runs cannot resolve the gain:
paired over the same 20 batches on the worker, 143.8 s (torch) against
143.3 s (QuACK). Not selected.

**Host.** The first Pod (`672oj5zkf0pf2y`, Xeon 8568Y+, 20.4-CPU quota,
shared) ran the round-3 recipe in 85.9-91.2 s with packs host-bound (16K pack
0.82 s, 0.65 s of it GPU busy). On round 2's machine (`b2h9j70ehcrazz`, Xeon
6960P, 34.85-CPU quota) the same recipe ran 75.3-77.7 s (four runs, mean
76.7 s). Binding the process to the GPU's NUMA node did not help.

**Stalls.** No allocator retries. Python's full garbage collections scan
about a million long-lived objects, 0.4-0.7 s each, about every third update
(`stalls.json`); freezing them (`gc: frozen`, once at the first optimizer
step) took the paired 20 batches from 155.5 to 147.0 s. In ten-update runs
it leaves steady updates unchanged alone (7.36 against 7.38 s, two runs) and
its first pack stalled for 9 s in both runs (unexplained); with
`OMP_NUM_THREADS=8` (torch otherwise uses 144 threads on a 34.85-CPU quota)
the steady update is 7.21 s and the runtime 75.1/75.9 s. Changing the thread
count inside a process invalidates `torch.compile`'s guards and sends the
hyper-connections to eager code (out of memory), so it must be set at start.

**CUDA graphs.** Not worth it here: inside a 16K pack the GPU is idle 10.7 ms
of 0.704 s (1.5%, 103 gaps, mostly copies outside the decoder layers;
`gaps_16k.json`). The step is GPU-bound on this host; the levers left reduce
GPU work (FP8 GEMM inputs, recompute for long rows, hyper-connection fusion).

Comparisons of options now run paired on the resident worker (each logical
batch timed under every arm, interleaved; about 3 minutes per comparison
against about 6 minutes of fixed startup per ten-update run).

**Query-blocked QSA kernel (selected).** On long rows FA4's 128 x 128 tiles
skip almost nothing: each query selects its own ~2,000 keys in groups of 4
across the row, so 95% of causal tiles run on a 28.7K row and 14% of the work
is attention a query selected (`qsa_long_rows.json`). Neighbouring queries
share most keys (16 adjacent queries select 2.35 times one query's set;
`qsa_union.json`), so `gleipnir.kernels.qsa_qblock` takes 16 queries x 8
heads (128 rows) over their combined key list with a 16-bit mask per key.
The backward is a query-block kernel for dQ and a key-block kernel for dK/dV
(chunked lists, one partial add per chunk); both use TMA gathers and
warp-specialized pipelines. ART's TileLang gather kernel was 2.4-3.3x slower
than FA4 even on long rows, and FA4 with GQA packing would skip at most 13%
more tiles. Per QSA layer, forward and backward (`qblock_e2e.json`):

| | FA4 | query-blocked |
| --- | --- | --- |
| 28.7K row | 39.8 ms | 21.4 ms |
| 20K row | 20.7 ms | 13.9 ms |
| 16K pack of 14 rows | 3.4 ms | 4.2 ms |

`qsa_attention_backend: fa4_qblock` uses it above 16,384 keys (one-row
packs). Ten-update runs, three alternating pairs: 78.3, 81.4, 79.0 s against
80.1, 87.5, 83.4 s (`r14*`); losses within the band.

**Host stalls found on the way.** (1) FA4 hashed our mask functions with the
`repr` of a captured function, which carries its address, so every process
recompiled every masked FA4 kernel (348 objects had piled up; baseline runs
paid it in the startup preflight, `fa4_qblock` runs in their first updates
as 10-90 s stalls); the masks now carry a stable `__cute_hash__`. (2) The
first FA4 call of a configuration in a process takes about 2 s even from the
cache; the first QSA call now runs FA4 once at six lengths (`fa4_qsa.warm_up`,
0.2-3 s). (3) Per-call buffers of about 1 GB fragmented the allocator near
the device limit; the kernel keeps them in a grow-only workspace. The
diagnosis used the `stack_sampler` patch (main-thread stacks every 20 ms;
the containers refuse ptrace, so py-spy cannot attach). Stalls of a few
seconds remain in both arms (`r14b2` update 5: 13.9 s against about 10).

**The remaining stalls are GPU-driver lock waits (Pod `b2h9j70ehcrazz`,
driver 595.112.07; `round4/stalls/`).** About half the ten-update runs lose
4-15 s to a few slow packs, at random places. Ruled out per pack: the CUDA
allocator (no retries, frees or allocations), CPU-quota throttling (0
events), page faults, host compaction (counters unchanged), Python GC,
compiles, lazy module loading (`CUDA_MODULE_LOADING=EAGER` was worse:
95 s), Inductor's compile workers (`TORCHINDUCTOR_COMPILE_THREADS=1`:
unchanged) and the stack sampler itself; thermal slowdown reads 0 and the
power cap keeps the clock at or above 1,620 MHz. In a stalled pack the
process is off the CPU (5.7 s wall, 1.5 s CPU) holding the GIL inside a
kernel launch. `nvidia-smi`, sampled alongside, freezes for 4.0-4.4 s (or
twice that) at the same moments, waiting in `os_acquire_rwlock_write`, the
driver's resource-manager lock, which all 8 GPUs of the host share; our
own threads queue on it then too (model loading, Adam, grouped GEMMs,
LoRA backward). The freezes come continuously while a training process
loads the model and in pairs about every 60 s while it trains, and not at
all over about 14 minutes of idle, plain-GEMM, pinned-host-table and
resident-worker loops. The lock holder is not visible from the container
(`dmesg` and ptrace refused). A clean run here takes 72.8-73.8 s; compare
options with paired worker timing or repeated runs.

**Glue kernels (selected: compiled query/key norms, QuACK router).** A
profile of a 16K pack with `fa4_qblock` (`profile_now.json`, `glue_map.json`)
puts the GEMMs at 42% of GPU time and memory-bound glue at about 40%: eager
elementwise ops and copies (141 ms), compiled hyper-connection, norm and gate
kernels (88 ms), expert gather and combine (47 ms). By source, the largest
eager items were the QSA query/key RMSNorm (about 20 ms, eager in Transformers;
`rms_norm: compiled` already existed), the router's `torch.topk` over 256
experts (13.5 ms, 280 us a call) and the residual-stream gradient adds after
the compiled hyper-connection backward (9.5 ms). QuACK 0.6.5 (in the lock)
has a fused top-k with softmax and backward: 0.036 ms a call, same experts,
`router: quack`. OpenPipe ART's fused Triton hyper-connection kernels (PR
#1286, commit `0462c6cc`) were slower than our compiled `hc_read`/`hc_write`
(read plus write, forward and backward, 16K tokens: 1.95 against 1.67 ms;
eager Transformers 7.87 ms), and their RMSNorm was slower than the compiled
one (0.86 against 0.13 ms on the query norm), so neither was adopted. GPU
busy time per pack with both selected options: 16K 672 -> 639 ms, 28.7K row
1,503 -> 1,424 ms; ten-update runs 74.2, 74.0, 76.2 s.

**B300 (Pod `yi3tphrlsxvub8`, B300 SXM6, 268 GiB, 1,100 W limit, 2,032 MHz;
AMD EPYC 9555 host, 13.6-CPU quota).** The same recipe (`fa4_qblock`,
compiled query/key norms, QuACK router) ran ten updates in 60.6 and 60.5 s
warm (steady 5.48 and 5.47 s), against 74.2, 74.0 and 76.2 s on the B200
(steady 6.63-6.92 s): 19% faster for $9.29 against $8.99 an hour. The
planner stores 34-40 of 40 layers per pack (B200: 15-31), and the two warm
runs agree to 0.1 s per update (no driver-lock stalls on this host); the
first run paid 24 s compiling FA4 for SM103 in update 5. Losses in the
band. FA4's backward-preprocess compile key omits the architecture, so the
B200 cache archive's FA4 objects fail on SM103 (`cudaErrorNoKernelImageForDevice`);
start a B300 with an empty FA4 cache or the B300 archive
`research/gleipnir/.runpod/caches/qwen4-train-b300-kernels-2026-12-15.tar.zst`
(sha256 `7d23ef99…`). The B200 archive after this round is
`qwen4-train-b200-kernels-2026-12-15-r4.tar.zst` (sha256 `7c86229f…`).

**Small glue fixes on the B300 (`glue_arms_b300.json`, `grouped_lora_b300.json`).**
GPU busy per pack with the full recipe went 561 -> 543 ms (16K) and 1,195 ->
1,163 ms (28.7K row): `ple: compiled` (the per-layer embedding block after its
projections as one compiled function: -1.9% / -1.6%), `moe_combine: compiled`
(-0.3% / -0.6%) and the indexer's count lookup in place of a 33.5M-query
`searchsorted` (0.45 -> 0.26 ms a call, identical results). Ten-update runs with
`ple` and `moe_combine`: 60.3, 59.5, 59.3 s (steady 5.36-5.44 s), against
60.6 and 60.5 s. Not selected: compiled rotary (0.4-0.6% slower) and
`dense_lora: grouped` (at most 0.5% faster). Each compiled replacement is at
least as close to an FP32 run of the eager code as the eager code itself, yet
any of these options moves one pack's loss by 0.0005-0.025 and its gradients
by 70-270% against a 0.7-1.0% run-to-run floor: the PLE gate's signed square
root has an ill-conditioned gradient in BF16 (eager 95% from FP32 on random
inputs), and routing amplifies small differences. Ten-update losses stay in
the usual band. Update 1 of every run carries about 3.5 s outside its packs
(once per process, likely the optimizer's first step).

**Fused hyper-connections (selected, `hc_fused_b300.json`).** One read and
write took 1.27 ms forward and backward at 16K tokens on the B300, most of it
memory passes over [N, 8192] (268 MB each): the up projection's output and
its gradient, a separate accumulation of the stream's two gradients
(120 us), and the write's backward in two kernels. `hyper_connections: fused`
([`qwen4_hc.py`](../../../src/gleipnir/kernels/qwen4_hc.py)) keeps the cuBLAS
projections and fuses around them: one pass forms the stream mix; one pass
forms the up and normed gradients (BF16, normed rebuilt from x so it is not
stored); the read returns the stream so the norm backward adds the write's
gradient; one write-backward kernel. A version computing the up projection
inside Triton tiles (no stored output) ran 2.66 ms, mostly a serial mix
backward (1.5 ms), and was dropped. Result: 1.12 ms per read and write
(28.7K: 2.24 -> 1.90 ms); GPU busy per pack 547 -> 527 ms (16K) and 1,181 ->
1,148 ms (28.7K row) at unchanged peak; ten updates 57.4, 57.4, 58.0 s
against 59.3-60.3 s. A first version that saved the normed stream raised peak
memory by 20-28 GiB per pack.

**QuACK expert GEMMs on the B300 (selected).** With the full recipe plus
`expert_gemm: quack`, the warm ten-update runs took 56.1 and 55.9 s (steady
5.02, 5.00 s) against 57.4, 57.4, 58.0 s (5.16-5.20 s); the first run spent
about 13 minutes tuning 90 GEMM roles for SM103. Outputs equal torch's bit
for bit on all 24 checked shapes (three token counts; rows- and K-grouped).
On the B200 the same option was within the stall noise.

**Gathered expert weight gradient (selected with `expert_gemm: quack`).** The
lean backward's A1 gradient runs as a K-grouped QuACK GEMM gathering x's token
columns (bit-identical; lean expert layer 4.32 -> 4.12 ms at 16K tokens).
Ten updates: 55.2 and 55.6 s warm (steady 4.93 s) against 56.1 and 55.9 s.
At 4.93 s per update the B300 trains 26.7K tokens/s: about 21% MFU by the
6 x 3B active-parameter convention against 2.25 PFLOP/s dense BF16 (the plan's
B200 figure; the B300's BF16 rate is the same), or about 25% with the FLOPs per
token implied by NeMo AutoModel's 17.5% (8,165 tokens/s per H100).

## Round 5 (2026-12-16): last-layer trim, B300 `au6np3ippwvn6q`

The loss reads one hidden state per sequence, at its last token, and the final
layer (39) is a QSA layer. `last_layer_trim: true`
([`qwen4_trim.py`](../../../src/gleipnir/training/backends/qwen4_trim.py))
keeps that layer's stream read, keys, values and the indexer's compressed keys
for every token, and runs the query projection, the indexer's query and top-k
selection, attention, the output projection, both stream writes and the MoE
block only at the decision rows (padded to 64 rows; cuBLAS refuses one-row
GEMMs under the runtime's strict BF16 reductions). On the tiny model in FP32
it reproduces the indexer's selection exactly and the full layer's logits and
gradients to 1e-5 (`tests/training/test_qwen4_trim.py`).

**The trainer's trim canary fails on Qwen 4 from routing noise, not error.**
Trim against untrimmed on a real pack differed by 0.25 in decision logits and
4.9% gradient relative L2 (tolerances 0.125 and 1%; the untrimmed repeat is
exact, so the noise floor is zero). Against an FP32 run of the same layer
([`trim_check.py`](trim_check.py), `trim_check.json`, base model) the trimmed
layer is as close as the full BF16 layer: output error 0.32/0.31% (29.5K
row), 0.47/0.42% (10 short rows), 1.9/1.0% (one 10K row); decision-margin
error 0.003/0.005, 0.023/0.012, 0.001/0.047; router top-8 flips against FP32
0/0, 2/1 and 1/1 rows. A one-row flip of the top-8 experts moves the output
by about 1%, which is the gap the canary sees. Timing runs used tolerances
0.1 and 0.5 (`last_layer_trim_gradient_tolerance`, `_logit_tolerance`).

**Speed.** The first version gathered each row's 2,051 selected keys; its
backward scatter-add (50 repeated rows from the padding into the same
addresses) took 0.32 s per 16K pack, so ten updates ran 62.8 and 66.9 s
against 55.1 and 52.3 s (`b9*`). Masked dense SDPA over every key fixed it
(worker `w50`, same packs, trim switched per call): 16K pack 0.511 -> 0.500 s,
28.7K row 1.088 -> 1.050 s, 8K pack unchanged; the ten logical batches, warm,
47.8 s against 49.7 s (-3.8%, about 0.19 s per update). The first pass over
new pack shapes cost about 0.7 s per update more (compilation and tuning), so
an epoch gains about 3-4% once warm: roughly 2 minutes of 51.

Not adopted for release training: like any kernel change in this MoE, the
trim moves scores by routing noise, so it needs a trained and evaluated
comparison against `fast-lr5e-5`
([round](../../training/gleipnir2_first_round/README.md)) first.

## Round 6 (2026-12-16): NVFP4 expert GEMMs, B300 `au6np3ippwvn6q`

User request: FP4 compute for the MLP (expert) inputs during training, to be
compared with the BF16 baseline (`fast-lr5e-5`) for quality.

**GEMMs.** QuACK's block-scaled grouped GEMM (`quack-kernels` 0.6.5 from the
lock, not the SonicMoE build the BF16 path uses) on NVFP4 operands (E2M1 in
1x16 blocks, E4M3 scales, FP32 per-tensor scale), 16K-token pack (131K routed
rows, 256 experts), against the BF16 QuACK grouped GEMM: forward gate/up
0.418 -> 0.139 ms, forward down 0.236 -> 0.126 ms, input gradient of down
0.244 -> 0.083 ms, of gate/up 0.452 -> 0.190 ms; 0.17% relative error
against the dequantized product. Grouped calls cannot accumulate into their
output; the epilogue's `C` operand adds instead.

**Quantizer** ([`nvfp4.py`](../../../src/gleipnir/kernels/nvfp4.py),
`tests/kernels/test_nvfp4.py`): one Triton kernel, bit-identical to QuACK's
reference quantizer with round-to-nearest (matching its scalar arithmetic:
division by a Python scalar is a multiply by the rounded reciprocal), with
stochastic rounding for gradients, gathered source rows, and scale factors
written straight into the padded per-expert 128-row tiles of the grouped
GEMM. It reads four BF16 as one 64-bit word and rounds with sm_100a's
`cvt.rn.satfinite.e2m1x2` / `cvt.rs.satfinite.e2m1x4` (software rounding made
it compute-bound at 0.29 ms). At 131K rows: 0.035 / 0.068 / 0.132 ms for
512 / 1024 / 2048 columns (round-to-nearest; stochastic +10%), gathered
2048-column rows 0.124 ms; the per-tensor `amax` 0.030 / 0.053 / 0.099 ms
(Triton, read bandwidth; torch's was 0.152 ms at 2048).

**Training path** (`training.expert_precision`, in
[`qwen4_experts.py`](../../../src/gleipnir/kernels/qwen4_experts.py)):
`nvfp4_forward` runs the frozen forward GEMMs in NVFP4 with a BF16 backward;
`nvfp4` also runs the input gradients in NVFP4 and releases the BF16 expert
weights from the GPU (64 GB; each parameter keeps its shape over one element,
and the BF16 paths refuse a released layer). Weights and gradients use Four
Over Six scales (each block's maximum mapped to 6 or 4, whichever errs less;
tensor scale `amax / 1536`), gradients round stochastically, activations round
to nearest. The LoRA terms stay BF16 and are added in the GEMM epilogue.

- **Activation scales are fixed per layer.** A tensor scale taken from each
  pack failed the packing canary (one sequence's change moved another's
  decision logit by 2.35): it lets packed sequences change each other's
  rounding. The trainer now calibrates each expert layer's two activation
  scales on the longest training example before any canary (`max |x|` times 4,
  rounded up to a power of two) and fixes them, as NVFP4 serving does with
  its static input scales; the largest later activation reached 0.61 of its
  scale (no saturation). Gradient scales stay per tensor: the canary's
  cross-sequence gradients are exactly zero, which FP4 keeps.
- **The `nvfp4` backward never recomputes the expert outputs.** A row's
  routing-weight gradient `<g, y>` equals `<act, g W2 + (g s2 B2ᵀ) A2ᵀ>`, the
  unweighted activation gradient the input-gradient GEMM makes anyway; a
  fused SiLU backward takes it there. The routed gradient rows are quantized
  straight from the token gradients and never written in BF16, and the
  gradient tensor scales are gathered in the kernels that produce the
  gradients. Tuned FP4 GEMM configurations persist across processes (the
  first ten-update FP4 runs spent about 100 s tuning).

Per expert layer and 16K pack (forward + backward): BF16 3.75 ms,
`nvfp4_forward` 3.80 ms, `nvfp4` 3.15 ms. Against fake-quantized FP32 the
NVFP4 forward differs by 0.9%; against BF16 (random weights) outputs differ
by 22% and gradients by 18-26%, the expected W4A4 error.

Ten-update benchmark (warm tunings; `fast-lr5e-5` recipe otherwise):

| Runs | Expert precision | Seconds | Train loss | Peak allocated (preflight) | Layer recompute |
| --- | --- | ---: | ---: | ---: | ---: |
| `f1n`, `f2n`, `h1n`, `h2n` | BF16 | 56.05, 55.14, 54.72, 53.20 | 0.291, 0.285, 0.290, 0.280 | 192.0 GB | 4.5% |
| `g2f` | `nvfp4_forward` | 51.75 | 0.307 | 210.1 GB | |
| `h1d`, `h2d` | `nvfp4`, BF16 experts kept | 50.77, 53.57 | 0.305, 0.311 | 227.3 GB | 11.1% |
| `r1d`, `r2d` | `nvfp4` | 51.58, 50.06 | 0.295, 0.305 | 162.9 GB | 1.5% |

Full NVFP4 takes 50.8 s against 54.8 s (7% faster) and 29 GB less peak
memory; between packs 43 GiB is allocated against 69 GiB. The stored-layer
planner turns the headroom into less recompute (106 of 119 packs store all 40
layers, against 84). Training losses run 0.01-0.02 higher, as the quantized
forward changes the logits. Neither precision is adopted: a trained,
evaluated comparison with `fast-lr5e-5` (0.9098 ID) comes first.

## Round 7 (2026-12-16): GPU idle time, B300 `au6np3ippwvn6q`

User request: reduce the GPU's idle time (the round 6 whole-batch profile put it
near 10%). Full NVFP4 recipe (`r1d`/`r2d`).

**Most of the measured idle time was the profiler's.** With Python stacks
recorded, a pack showed 16-26% idle; traced with CUDA activity only it shows
0.6% (16K-token pack, 0.463 s), 1.2% (13K tokens in 22 rows, 0.376 s) and none
on the 28.7K-token row: within a pack the host stays ahead of the GPU. Over a
whole logical batch (7 packs, 117K tokens) the GPU idled 8.2% of 4.23 s
(9 packs: 5.3%), 10-13 ms at each pack boundary plus the update's end.

**The adaptive microbatcher's profile drained the queue at every pack.** With
`adaptive_microbatching.profile` (on in the default config) it synchronized
before and after each pack to time it, so the GPU waited while the host ran
`model.train()` over every module, read memory statistics (1-4 ms each through
`torch.cuda.memory_stats`) and collated the next pack. Packs are now timed
with CUDA events, read after the update's loss check synchronizes; peak
memory is read as before (the caching allocator counts allocations on the
host). Same batches, alternating old and new loops three times each: 4.16 ->
4.02 s (7 packs) and 5.33 -> 5.17 s (9 packs), 3.4% and 2.9%, losses
identical. Records now say `"profiling": "cuda_events"`; their `seconds` are
GPU time per pack. Ten-update runs: 50.49 and 50.64 s (`e1d`, `e2d`) against
51.58 and 50.06 s (`r1d`, `r2d`), within run-to-run spread.

**Between updates the GPU barely idles.** A trace of updates 4-6 of a real run
(`step_trace` patch) puts about 10 ms per update in the optimizer step and
33 ms of idle time per update outside the logical-batch step; the rest of the idle
time is inside updates, in runs of small kernels the host launches no faster
than the GPU runs them.

**cuDNN's C++ launcher never ran.** Every Gated DeltaNet call fell back to
Python (`'tvm_ffi.core.Tensor' object has no attribute 'data_ptr'`, about
8,000 warnings per training log, Gleipnir 2 runs included): the launcher needs
tvm-ffi 0.1.13 or later, the lock holds 0.1.11, and the FlashQLA target (on
`PYTHONPATH` for TileLang) carries its own 0.1.11 ahead of the environment's.
With tvm-ffi 0.1.16 and the target left off the path, the launcher replays its
recordings bit for bit (440 of 440 in verify mode) and cuts a GDN call's host
time from 472 to 315 µs, but the ten-update time did not move (50.44 s,
`c2d`; the first run after the upgrade recompiled the CuTe DSL kernels,
76.06 s): the GPU, not the host, sets the pace. Not adopted; the lock and
the Pod stay on 0.1.11.

**QSA key-gradient kernel** (`_key_grad_tma_kernel`, 212 ms per 7-pack
batch): on the 28.7K-token row it takes 9.16 ms at 64-key blocks with 31% of
the computed score pairs selected; 128-key blocks would cut gather traffic by
37% but their two FP32 gradient accumulators at head dimension 256 fill
Blackwell's tensor memory, and splitting them recomputes the scores. Larger
query tiles overflow shared memory when pipelined (17-23 ms unpipelined). A
2-CTA CuTe DSL rewrite is the remaining option, worth about 2% of a step; not
pursued.

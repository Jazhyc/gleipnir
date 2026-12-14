# Qwen4-35B-A3B training: profile and speed-up

Status: completed (2026-12-14). One Runpod B200 (user authorization
2026-12-14: profile the Qwen 4 training loop, then cut end-to-end training
time, testing each kernel or component change in isolation before a ten-update
run; autonomous). Plan and levers:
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

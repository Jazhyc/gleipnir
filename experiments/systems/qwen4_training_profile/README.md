# Qwen4-35B-A3B training: profile and speed-up

Status: running (2026-12-14). One Runpod B200 (user authorization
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

Pending.

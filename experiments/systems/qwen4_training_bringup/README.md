# Qwen4-35B-A3B packed LoRA training bring-up

Status: CPU bring-up complete on 2026-12-13: the unmodified trainer trains a
tiny random Qwen 4 end to end, and the focused tests pass. A one-B200 GPU
bring-up (user authorization 2026-12-13, stack only) is frozen below and
running. Training quality is unmeasured, and hyperparameter work waits for
funding (user, 2026-12-12).

## Question

Can the monitor trainer fine-tune Qwen4-35B-A3B, the selected base of Gleipnir 2
([decision](../../../docs/decisions/evaluation/qwen4_35b_gleipnir2_base.md)),
without changing the frozen Qwen3.5 and Qwen3.8 recipes? It must keep their
contract: packed examples stay independent, FP32 LoRA masters sit on a frozen
BF16 base, and the update checks catch nonfinite or missing gradients.

## What is different about Qwen 4

- **Sparse full attention (QSA).** The 10 full-attention layers are 16Q/2KV,
  head dim 256, with an indexer that keeps at most 2,048 earlier tokens per
  query (blocks of four). Above that budget, dense attention is a different
  model. Our segmented-SDPA router would compute it, so the Qwen 4 recipe never
  installs it. Transformers builds a boolean top-k mask per QSA layer, from
  `cu_seq_lens_q` when sequences are packed, and calls stock SDPA. The
  selection reaches attention only as indices, so the indexer gets no gradient
  and is never adapted.
- **Gated DeltaNet.** The 30 GDN layers have exactly the Qwen3.5-4B shapes
  (16 key and 32 value heads of dim 128). Transformers calls the module-level
  FLA and causal-conv1d kernels with `cu_seqlens` and `seq_idx`. Without them
  it refuses packing.
- **Hyper-connections.** Four residual streams (8,192 wide) replace the
  per-layer norms.
- **Experts.** 256 routed experts (top 8) plus a shared expert. The routed
  experts are fused 3D parameters that only PEFT ≥ 0.22 can adapt
  (`target_parameters`). The router and the shared-expert gate stay frozen,
  and the router's auxiliary loss is not applied.
- **Tokenizer.** Qwen's own tiktoken tokenizer, with prompts built as ids from
  chat messages, as in the [screen](../../evaluation/qwen4_ood/README.md).
- **Versions.** Qwen 4 needs Transformers ≥ 5.26 and PEFT ≥ 0.22. The
  bring-up ran in its own environment
  ([requirements-cpu.txt](requirements-cpu.txt), kept as the record of what
  ran); since 2026-12-14 the lock's `train` group holds the same core versions
  and new work installs from it (`./setup_dev.sh train`).

## The recipe

`student.training.packing_recipe: qwen4_transformers_qsa`
([`gleipnir.training.backends.qwen4`](../../../src/gleipnir/training/backends/qwen4.py))
is opt-in. Without it the trainer runs the existing recipe, unchanged. A Qwen 4
model refuses any other recipe, and this recipe refuses any other model. The
recipe:

- requires BF16 LoRA with SDPA, adaptive microbatching, fresh adapters,
  `tokenizer_loader: qwen4_reference` and per-example binary losses;
- runs GDN on pinned FLA or, behind the trainer's FLA model canary, pinned
  FlashQLA. Qwen 4 calls one module-level GDN kernel, so the recipe gives each
  GDN layer the `chunk_gated_delta_rule` slot that the FlashQLA installer
  swaps, and passes the kernel only its canonical arguments;
- refuses selective compile, final-layer trim, FA4, the FP4 paths and indexer
  targets until each is validated on this model;
- breaks tied indexer scores by block order (`select_topk_indices(...,
  deterministic=True)`), which keeps the same blocks as the scoring patch
  [`canonical_topk.py`](../../evaluation/qwen4_ood/canonical_topk.py);
- turns off reduced-precision BF16 reductions on GPU;
- makes finite- and missing-gradient checks mandatory.

Other trainer options, all optional:

- `student.lora.target_parameters` adapts fused parameters, for example
  `[mlp.experts.gate_up_proj, mlp.experts.down_proj]`.
- `student.lora.expert_rank` gives those parameters their own rank, keeping
  the dense alpha/rank ratio. PEFT's rank there is per expert. At rank 128,
  expert LoRA on Qwen4-35B-A3B would be 7.4B parameters with about 110 GiB of
  FP32 master, gradient and Adam state. At rank 8 it is 0.46B and 7 GiB, and
  at rank 16 it is 0.92B and 14 GiB.
- `student.training.experts_implementation` takes `grouped_mm` (the default)
  or `eager`.

The campaign command builder passes each of these only when a job sets it.

## Checks (CPU, FP32, random weights)

Commands:

```bash
.venv-qwen4-cpu/bin/python -m pytest tests/training/test_qwen4_training.py
.venv-qwen4-cpu/bin/python -m experiments.systems.qwen4_training_bringup.run_trainer_cpu --output <scratch>
```

[`cpu_reference.py`](cpu_reference.py) builds a tiny Qwen 4 from a config: 8
layers, QSA at 3 and 7, an indexer budget of 16 tokens, 8 experts. It also
replaces the two packed GPU kernels with per-segment references for the checks.
The trainer run uses the pinned `tiny-random/qwen4-moe` checkpoint (revision
`63b03285…`; all four of its tokenizer files match the audited hashes) with
synthetic rows of up to 3,042 tokens, past its 2,048 budget.

| Check | Result |
| --- | --- |
| The sparse path is active (budget 16 vs 4,096, 70 tokens; real budget, 2,600 tokens) | logits differ by 0.0074 and 0.0041 |
| Packed readout vs separate forwards (70+5+41 tokens; 2,600+700+37) | max difference 1.5e-8 and 3.0e-7 |
| Our packing as written, before this change | `KeyError: 'indexed_attention'` |
| Packed readout outside the Qwen 4 runtime | refused |
| Expert kernels: `grouped_mm` vs eager | identical forward; loss equal, gradients within 3.3e-6 relative |
| Non-reentrant gradient checkpointing | identical loss and gradients |
| LoRA on attention, GDN, shared and routed experts | every gradient present and finite; routed-expert gradients nonzero; indexer untouched |
| Deterministic top-k | repeat runs bit-identical; restored on exit |
| Prompt ids vs the screen's `render_ids` (with `<|endoftext|>` in user text) | identical |
| Trainer, end to end (two updates, expert rank 2) | both packing canaries pass with zero cross-example gradient; preflight passes; loss 0.6946, then 0.6937; 156 FP32 adapter tensors saved |

These show the stack runs and keeps examples apart on CPU references. They are
not GPU kernel parity and say nothing about speed or quality.

## GPU bring-up (frozen 2026-12-13, before launch)

**Question.** Does the recipe run on real weights on one B200 at the 4B
packed benchmark's setting, and how fast? This tests the stack, not the
recipe's quality: no evaluation, and the adapters are not kept as candidates.

**Setup.** One Runpod Secure Cloud B200, image `gleipnir-serve:1.3`, 300 GB
container disk, no volume; [`setup_gpu.sh`](setup_gpu.sh) builds torch 2.14.1
(CUDA 13.0) with the CPU pins, FLA 0.5.2, Dao causal-conv1d 1.6.2.post1 built
for SM100, and FlashQLA `da06429` (v0.1.3) in its isolated target. Every step
runs with `FLA_DISABLE_BACKEND_DISPATCH=1`, as the Qwen3.5/3.8 recipes do, so
FLA stays on its default Triton kernels.
[`prepare.py`](prepare.py) derives the jobs from the 4B `budget-16k` job and its
32-row preflight (same 320 rows, Kimi soft targets, selection, seed, LR 5e-5,
dense rank 128/alpha 256, batch 32, adaptive packs of up to 16,384 tokens and 8
rows, max length 29,696). They change only the model, the Qwen 4 tokenizer
and recipe, LoRA on attention, GDN, shared and routed experts (expert rank 8),
every decoder layer checkpointed (non-reentrant), and no selective compile.

**Steps**, in order, each stopping the sequence on failure:

1. [`gpu_kernel_check.py`](gpu_kernel_check.py) on a tiny Qwen 4 with the real
   kernels: packed vs separate forwards and kernels vs the torch references,
   at lengths around the convolution width, the 64-token GDN chunks and the
   indexer budget (2,047, 2,049), in FP32 and BF16. Passes if FP32 relative
   L2 errors are ≤ 1e-2, outputs are finite, the slots hold FLA, and the
   input gradient of a loss on the last sequence is exactly zero on the other
   sequences.
2. `preflight-fla` (one update on the 32 longest rows): load, kernel
   resolution (FLA and causal-conv1d, never the torch fallback), both packing
   canaries, the longest-pack preflight.
3. `runs-fla`: ten updates on the 320 rows. Record update times (the first
   separately), tokens/s, peak memory, losses and gradient norms.
4. `preflight-flashqla`, then `runs-flashqla`: the same with FlashQLA, whose
   strict model canary against FLA (losses within 1% + 0.01, master-gradient
   relative L2 ≤ 0.05) must pass before any update.
5. Added 2026-12-13, before either ran: [`fast_path_check.py`](fast_path_check.py)
   on the GPU, then two more arms, each adding one change to the arm before
   it, each a preflight then ten updates:
   - `fla-tilelang` (first frozen on FlashQLA as `flashqla-tilelang`; moved
     to FLA before it ran, once FlashQLA failed selection) runs QSA on OpenPipe ART's TileLang sparse kernel
     ([vendored](../../../src/gleipnir/kernels/tilelang_qsa.py) unchanged at
     `23948a11`) instead of the dense mask and SDPA.
   - `fla-tilelang-actlora` applies the expert LoRA (rank 8) to
     activations, `x W_eᵀ + s·(x A_eᵀ) B_eᵀ` through rank-8 grouped GEMMs,
     instead of PEFT's weight delta, which builds `W_e + s·B_e A_e` for all
     256 experts every forward and recompute and returns a full-size weight
     gradient. The PEFT parameters and saved adapter are unchanged.

   The check passes if, per case, the fast path is finite, its cross-sequence
   input gradient is exactly zero, and its FP32-relative L2 error (logits and
   input gradients for QSA; outputs and LoRA gradients for the experts) is at
   most 1.5 times the replaced path's plus 1e-3. It also times one QSA call
   (16,384 packed tokens, budget 2,048) and one real-size expert block, forward
   and backward; single rows of 16,384 and 29,349 tokens were added to the QSA
   timing after the arms ran, to explain their result. The arms keep the
   strict canary of their recipe.

**Stop on** out-of-memory, nonfinite or missing gradients, a failed canary,
a kernel fallback, or a wrong update count. A failure is debugged on the Pod
while debugging is productive; otherwise the Pod is terminated after
collection and the failure recorded.

**Selection.** FlashQLA becomes the Qwen 4 GDN default only if its canary
passes and its mean update (after the first) is faster than FLA's. Each later
change is kept only if its check and canary pass and its mean update is
faster than the arm before it; if FlashQLA is not kept, the later arms are
built on FLA instead. Speed is
compared with the 4B's 4.924 s and the 27B's 27.80 s mean updates for context
only, since the token counts differ.

## GPU results (2026-12-13, Pod `1k90lbhohmi8rl`)

Ten updates each on the 320 rows (1,317,981 tokens, about 132K per update, the
same 75 packs in the same order in every arm), B200, torch 2.14.1+cu130, cuDNN
9.24, Triton 3.8.0, Transformers 5.27.1, PEFT 0.22.0. Steady means exclude the
first update, as the selection rule says. Receipts are under `results/qwen4_training_bringup/runs/`,
logs under `logs/runpod/qwen4_training_bringup/`.

| Arm | Mean (median) s/update, updates 2–10 | Train runtime s | Peak GiB | Loss, updates 1–5 / 6–10 |
| --- | --- | --- | --- | --- |
| `fla` | 34.54 (32.40) | 341.5 | 161.6 | 0.2784 / 0.2819 |
| `flashqla` | 36.53 (34.20) | 386.9 | 161.6 | 0.2982 / 0.2614 |
| `fla-tilelang` | **29.97** (29.40) | 298.4 | 159.9 | 0.2928 / 0.2623 |
| `fla-tilelang-actlora` | 30.16 (29.70) | 300.1 | 158.9 | 0.2791 / 0.2761 |

The losses stay in one band (0.26–0.30, gradient norms 2.2–3.0) on every
path, so the BF16 MoE parity failures below don't show up as a training
difference over ten updates. Under the selection rule:

- **FlashQLA is not kept.** Its slowest updates coincide with TileLang
  compiling for new pack lengths (17 compiles), and otherwise it ties FLA, so
  Gated DeltaNet is not where the time goes. Its model canary against FLA
  (gradient relative L2 0.63) is the same MoE routing noise as packing (0.65,
  below). The later arms were moved to FLA before they ran.
- **ART's TileLang QSA is kept** (−13% per update, −1.7 GiB). Qwen 4 runs set
  `qsa_attention_backend=tilelang_qsa`, with TileLang from the isolated
  FlashQLA target on `PYTHONPATH` (`run_gpu.py` does this).
- **Activation-side expert LoRA is not kept**: 0.6% slower (within the
  per-update noise) for 1 GiB less peak memory. The expert LoRA is a small
  share of the step, so its 1.18× isolated gain doesn't show.

For context only: on the same rows (about 131K tokens per update in their
tokenizer) the 4B took 4.92 s and the 27B 27.80 s with every layer
checkpointed, as here, or 24.99 s in its selected recipe (trim, 12 stored
attention layers), so Qwen 4 is 8% and 20% slower than the 27B despite about
3B active parameters.

**Why a kernel slower in isolation sped the step up.** The first speed check
timed QSA only on a 16K pack of 4K–8K rows, where TileLang is 0.74× dense
masked cuDNN. Training packs reach single 29K-token rows, and
`fast_path_check_lengths.json` (the same check, rerun after the arms at the
training shapes, with mask building timed separately) shows where it turns
around. Times are one QSA forward and backward:

| Pack | Masked SDPA | of which mask building | TileLang | Speed-up | Peak GiB SDPA / TileLang |
| --- | --- | --- | --- | --- | --- |
| 8K + 4K + 4K | 39.1 ms | 1.0 ms | 52.4 ms | 0.75× | 1.63 / 1.66 |
| 16,384 | 38.9 ms | 1.0 ms | 53.6 ms | 0.73× | 1.63 / 1.66 |
| 29,349 | 195.2 ms | 2.7 ms | 95.4 ms | 2.05× | 3.98 / 2.98 |

Masked cuDNN costs five times as much at 1.8 times the length, while TileLang's
cost grows with length × 2,048. Matching the 75 packs between `fla` and
`fla-tilelang` (43 s saved over ten updates):

| Pack length | Packs | FLA s | TileLang s | Saved s |
| --- | --- | --- | --- | --- |
| under 8K | 20 | 71.8 | 52.9 | 18.9 |
| 8–16K | 23 | 87.3 | 82.5 | 4.8 |
| 16–24K | 20 | 92.4 | 86.4 | 6.1 |
| 24K and over | 12 | 86.8 | 73.7 | 13.1 |

- The packs of 24K and over save about 1.1 s each, as the isolated 2× predicts
  for ten QSA layers run forward, recomputed and run backward.
- 16 s comes from one pack (8,664 tokens, six rows, longest 3,122) that takes
  18.3 s with masked SDPA in `fla` and 20.4 s in `flashqla`, against 2.2 s
  with TileLang. A second pack of short rows (7,157 tokens, twelve rows) took
  20.6 s in `flashqla` but 1.7 s in `fla`, so this is not a fixed property of
  the shape. Both ran near the peak (164 GiB reserved of 178), and the cause
  was not measured: allocator retries near the memory ceiling, which
  TileLang's lower peak would avoid, are the leading candidate.
- The 8–24K packs save 0.2–0.3 s each, which the isolated timing doesn't
  predict (it predicts a small loss below about 16K). Not explained.

[`fast_path_check.py`](fast_path_check.py) passed in both runs:

- ART's TileLang QSA (compiles with TileLang 0.1.12) is as close to FP32 as
  masked SDPA in every case (logits 1.31e-2 vs 1.26e-2 at 2,047/2,049/37
  tokens) with exactly zero cross-sequence input gradients.
- Activation-side expert LoRA is as close to FP32 as PEFT's weight delta
  (outputs 5.9e-3 vs 6.1e-3; LoRA gradients 8.2e-3 vs 7.4e-3). One real-size
  expert block at 16,384 tokens: 8.3 vs 9.9 ms forward and backward (1.18×),
  2.5 vs 3.8 GiB peak.

The compiled kernels (Triton, TileLang, Inductor, the isolated FlashQLA target
and the causal-conv1d build for torch 2.14.1+cu130 on B200) are archived on the
box as `research/gleipnir/.runpod/caches/qwen4-train-b200-kernels.tar.zst`
(312 MB, SHA-256 `15f0354f…a2166`; extract at `/` on a Pod from image `1.3`
with the `/root/qwen4-train` venv).

**Changes made during the bring-up** (2026-12-13, each found on the Pod and
covered by a CPU test or a GPU probe):

- *n-gram convolution.* Qwen 4's per-layer-embedding block convolves with
  dilation 3, which Dao's kernel rejects; Transformers then falls back to a
  torch convolution that runs across packed boundaries. Packed calls with a
  dilation now use a masked shifted-tap convolution
  (`packed_dilated_causal_conv1d`); undilated calls stay on Dao's kernel.
- *Hub kernels.* Transformers 5.27 kernelizes on every `train()`/`eval()` and
  would replace the pinned kernels with downloads; the jobs set
  `USE_HUB_KERNELS=0` and the recipe refuses kernelized models.
- *n-gram ids.* The packed forward passes `ple_input_ids` with
  `inputs_embeds`, so Qwen 4 does not recover them by matching embeddings
  against the vocabulary.
- *cuDNN.* cuDNN 9.24's masked SDPA backward returns NaN at head dim 256 below
  about 124 tokens (any explicit mask, even all-true; `is_causal` and head dim
  128 are fine). Masked QSA calls under 256 tokens go to the memory-efficient
  kernel (1.3 vs 1.1 ms at that size); longer ones stay on cuDNN.
- *Checkpointing in the canaries.* Transformers checkpoints only in training
  mode, and PEFT's expert weight delta keeps each layer's adapted expert
  weights (1.5 GB) for backward, so the eval-mode objective pass of the
  packing canary ran out of memory at 171 GB whatever the length. For Qwen 4
  (dropout off, no other training-mode behaviour) both the packing canary's
  objective pass and the FlashQLA model canary run in training mode, and the
  packing canary's layer hooks skip the backward recompute.
- *Parity is not achievable in BF16 for this MoE.* Packed and separate
  forwards agree bit for bit through layer 0; from layer 1 the varlen GDN and
  convolution kernels differ by BF16 rounding (relative L2 4e-3), and expert
  routing (top 8 of 256) turns that into 4–7% at the first MoE output and a
  readout KL of 0.03–0.05 (two 127/129-token rows). A one-ulp change to one
  GDN output in the plain unpacked path moves the readout as much (KL
  0.022–0.028), as does swapping in the torch reference kernels. The packing
  canary's loss (2%) and gradient (0.05) parity therefore fail (losses
  0.5245/0.4820, gradient relative L2 0.65) while every isolation check is
  exact. On the user's instruction the jobs carry a recorded
  `packing_timing_authority`, which waives only the parity checks, and the
  FlashQLA arms use the `selected_finite` model-canary policy (strict parity
  still recorded); the arms are judged on their ten-update losses.
- *Memory.* The 32-row longest-row preflight (single rows up to 29,349 tokens)
  peaks at 160 GiB allocated of 178 with PEFT's weight delta. One 29,696-token
  forward and backward with training LoRA peaks 53 GB above the 106 GB of
  weights.

**Known limits.** Transformers' QSA mask is dense (0.25 GiB per QSA layer
call at 16K packed tokens) and masked SDPA cannot use the flash kernel; long
rows will need a sparse kernel such as OpenPipe ART's Apache-2.0
`tilelang_qsa.py` (16Q/2KV D256 forward and backward; cuDNN-frontend's
`qsa_forward/backward` supports only 12:1 layouts). Before any evaluation, the
adapter's training-forward scores need parity with the vLLM FP8 serving
recipe.

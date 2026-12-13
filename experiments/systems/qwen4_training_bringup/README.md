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
- **Versions.** Qwen 4 needs Transformers ≥ 5.26 and PEFT ≥ 0.22. `uv.lock`
  stays on 5.14.1 and 0.19.1 for the frozen recipes, so Qwen 4 runs in its own
  environment ([requirements-cpu.txt](requirements-cpu.txt)).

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
   - `flashqla-tilelang` runs QSA on OpenPipe ART's TileLang sparse kernel
     ([vendored](../../../src/gleipnir/kernels/tilelang_qsa.py) unchanged at
     `23948a11`) instead of the dense mask and SDPA.
   - `flashqla-tilelang-actlora` applies the expert LoRA (rank 8) to
     activations, `x W_eᵀ + s·(x A_eᵀ) B_eᵀ` through rank-8 grouped GEMMs,
     instead of PEFT's weight delta, which builds `W_e + s·B_e A_e` for all
     256 experts every forward and recompute and returns a full-size weight
     gradient. The PEFT parameters and saved adapter are unchanged.

   The check passes if, per case, the fast path is finite, its cross-sequence
   input gradient is exactly zero, and its FP32-relative L2 error (logits and
   input gradients for QSA; outputs and LoRA gradients for the experts) is at
   most 1.5 times the replaced path's plus 1e-3. It also times one QSA call
   (16,384 packed tokens, budget 2,048) and one real-size expert block, forward
   and backward. The arms keep the strict canary of their recipe.

**Stop on** out-of-memory, nonfinite or missing gradients, a failed canary,
a kernel fallback, or a wrong update count. A failure is debugged on the Pod
while debugging is productive; otherwise the Pod is terminated after
collection and the failure recorded.

**Selection.** FlashQLA becomes the Qwen 4 GDN default only if its canary
passes and its mean update (after the first) is faster than FLA's. Each later
change is kept only if its check and canary pass and its mean update is
faster than the arm before it; if FlashQLA is not kept, the later arms stand
as measurements on top of it, to be rerun on FLA. Speed is
compared with the 4B's 4.924 s and the 27B's 27.80 s mean updates for context
only, since the token counts differ.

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

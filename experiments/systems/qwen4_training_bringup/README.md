# Qwen4-35B-A3B packed LoRA training: CPU bring-up

Status: CPU bring-up complete on 2026-12-13. The unmodified trainer trains a
tiny random Qwen 4 end to end, and the focused tests pass. Nothing has run on a
GPU. Real weights, memory, speed and training quality are all unmeasured. Qwen 4
training and pilots wait for funding (user, 2026-12-12).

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

- requires BF16 LoRA with SDPA, FLA for GDN, adaptive microbatching, fresh
  adapters, `tokenizer_loader: qwen4_reference` and per-example binary
  losses;
- refuses FlashQLA, selective compile, final-layer trim, FA4, the FP4 paths
  and indexer targets until each is validated on this model;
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

## GPU stage (not run; freeze before launch)

On one B200, with real weights:

- Load in BF16 (113.6 GB, including the 41 GB n-gram table; about 70 GB
  without it) and record where the n-gram table lands.
- Run the packing canaries at lengths around the indexer budget (2,047, 2,048,
  2,049, 4,096) and around the GDN scan and chunk sizes.
- Run the longest-batch preflight at the packed row size.
- Time the ten-update benchmark, then decide the expert rank.

Expected limits:

- Transformers' QSA mask is dense: 0.25 GiB per QSA layer call at 16K packed
  tokens and 1 GiB at 32K. Masked SDPA cannot use the flash kernel.
- Long rows will need a sparse kernel. OpenPipe ART's Apache-2.0
  `tilelang_qsa.py` has forward and backward for 16Q/2KV D256. cuDNN-frontend's
  `qsa_forward/backward` supports only the 12:1 layouts.
- FlashQLA's GDN kernels match the GDN shapes, but they are not wired up for
  this model.
- Before any evaluation, the adapter's training-forward scores need parity
  with the vLLM FP8 serving recipe.

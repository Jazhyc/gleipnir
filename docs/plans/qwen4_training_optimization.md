# Qwen4-35B-A3B training: profiling and optimization notes

Status: paused by the user on 2026-12-15 after four rounds; Gleipnir 2
training comes next ([plan](gleipnir2_training.md)). Don't resume speed work
unprompted. An update went from 30.0 s (bring-up, B200) to 4.93 s on one B300,
about 21% MFU, ahead of NeMo's 17.5%
([round 4 finding](../findings/systems/qwen4_training_speed_round4.md)).
Date: 2026-12-13; brought up to date with rounds 1–4 on 2026-12-15.

This page keeps the reasoning and the open levers. The selected options live
in the [recipe decision](../decisions/systems/qwen4_training_speed_recipe.md);
timings and receipts are in the
[experiment](../../experiments/systems/qwen4_training_profile/README.md) and the
findings for [round 1](../findings/systems/qwen4_b200_training_speed.md),
[rounds 2–3](../findings/systems/qwen4_b200_training_speed_rounds2_3.md) and
[round 4](../findings/systems/qwen4_training_speed_round4.md). When this page
and those records disagree, the records win.

## Why optimize

User direction, 2026-12-13: Qwen 4 is the base for both Gleipnir 2 and
Gleipnir 3. Gleipnir 3 will try many data-generation strategies and scale up to
the larger models in the Qwen 4 family, so speed-ups pay back over many runs,
custom kernels included. Two consequences still hold:

- **Prefer work that carries over to the larger Qwen 4 models.** Experts,
  hyper-connections and QSA kernels should be written for general shapes, not
  tuned only to the 35B-A3B. Larger models will likely need more than one GPU,
  which brings expert-parallel communication in.
- **Fixed per-run cost matters too.** In the bring-up, a ten-update job took
  818 s, of which 341.5 s was training; loading, canaries and saving took the
  rest, and the separate preflight 805 s more. It's small next to an epoch but
  large for short data-generation pilots. Faster loading, canaries reused from
  an accepted receipt and one resident model across pilots would cut it.

The user stopped on 2026-12-15 because a step now costs about what Qwen 3.5 4B
training did and the remaining levers return little.

## The current recipe, in brief

What a Gleipnir 2 run actually does, so older notes aren't mistaken for it:

- **Memory and recompute.** The 38 GiB n-gram table sits in pinned host memory
  (`ngram_table: host`). Layers are checkpointed by default, but
  `stored_layers: true` keeps, before each pack, the activations of as many
  layers as predicted memory allows: the n-gram layer first, then the QSA
  layers, then the Gated DeltaNet layers
  ([`qwen4_memory.py`](../../src/gleipnir/training/backends/qwen4_memory.py)).
  On a B200, 16K packs store all 40 layers and rows over 16K tokens store
  16–26; on a B300 (288 GB), 34–40 of 40. Recompute is under 1% of a B300
  update.
- **Logits.** The LM head projects only each example's last token (the
  decision position, via `logits_to_keep`), and the loss reads the two label
  logits there.
- **Kernels.** QSA on FA4, with a query-blocked kernel for calls over 16K keys;
  cuDNN Gated DeltaNet with a split convolution; expert LoRA concatenated into
  the frozen expert GEMMs, run on QuACK's grouped GEMMs; fused dense LoRA;
  Triton hyper-connections; compiled norms, PLE and MoE combine; QuACK router.
  BF16 base weights and a BF16 residual stream (user decision).
- **Hardware.** One B300 is preferred: 19% faster than a B200 at about 3% more
  per hour, mostly from storing nearly every layer.
- **Release caveat.** The new attention and GDN kernels and the BF16 stream
  need one trained-and-evaluated comparison against the bring-up path before a
  release run (recipe decision).

## Levers and what became of them

| Lever (original order) | Outcome |
| --- | --- |
| 1. N-gram table off the GPU | Done (round 3): host table plus stored layers (102 → 81 s on the ten-update benchmark). |
| 2. Trim the last layer | Open, not supported: the Qwen 4 backend rejects `last_layer_trim`, whose module targets Qwen 3.5's gated full-attention final layer. Expected under 2%: it skips most of one of 40 layers, and that layer (QSA) is usually stored, so there is little recompute to save. The 4B's −5.3% doesn't transfer. Needs a Qwen 4 version that also handles the hyper-connection streams, with its own gradient-parity canary. |
| 3. Compile the hyper-connections | Done: compiled, then Triton kernels (round 4). ART's fused kernels were slower. |
| 4. Expert path | Done: concatenated expert LoRA with QuACK grouped GEMMs and a gathered weight gradient. SonicMoE as a whole was not adopted: its fused epilogues have no place for per-expert LoRA. |
| 5. QSA on FA4 | Done, plus the query-blocked kernel for long rows. TileLang QSA is slower. |
| 6. FP8 base weights / GEMM inputs | Not adopted: FP8/MXFP8 expert GEMMs lost their gain to LoRA and quantization overhead. A B300 already stores nearly every layer, so the memory case is gone. NVFP4 GEMM inputs stay a later arm, measured against a BF16 quality baseline. |
| 7. Multi-GPU expert parallelism | Not started; needed for the larger Qwen 4 models, not for one 35B-A3B GPU. |

Also not adopted: FlashQLA, compiled rotary, grouped dense LoRA, CUDA graphs
(1.5% GPU idle), `gc: frozen`, a smaller memory reserve.

## What is left

From the round-4 profile, a tail. The large GEMMs already run at 75–80% of
peak:

- long-row QSA attention, about 6–7% (a CuTe-DSL sparse kernel, days of work;
  declined by the user on 2026-12-15);
- eager glue, 2–4%;
- dense LoRA, about 1%;
- the last-layer trim, under 2% (above);
- recompute on long rows, under 1% on a B300 (declined).

On the B200, waits on the driver's resource-manager lock (the host's, not
ours) add 1–4 s stalls, so compare 1–2% effects with three or more repeats per
arm, preferably on a B300.

## Cautions for any new kernel

- **Judge by step time, not MFU.** MFU's 6 × parameters count assumes full
  training. With a frozen base we skip the base weight gradients, and the trim
  or decision-only logits cut real work without raising MFU.
- **Our kernel record is mixed.** The MXFP8 attention kernels failed numerical
  parity, native FP4 MLPs were 53% slower than BF16
  ([finding](../findings/systems/b200_fp4_mlp_lora.md)), and the Four Over Six
  FP4 work failed its compile gates. Every kernel needs the canary and a
  matched end-to-end timing; a fast isolated benchmark proves nothing.
- **Single-pack gradient comparisons are chaotic** on this model (routing and
  the PLE gate amplify rounding), so check closeness to an FP32 run of the
  eager code instead.
- **Parity isn't quality.** Gleipnir 1's BF16/FA4 cell passed parity and still
  lost 4.2 ID and 3.4 OOD macro pAUROC@20
  ([decision](../decisions/systems/b200_bf16_sdpa_training_default.md)).

## Reference stacks (docs only, not run by us)

- [NeMo AutoModel](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/qwen/Qwen4-35B-A3B):
  Hugging Face models with FSDP2 and EP; LoRA on QSA projections and routed
  experts; every layer checkpointed; QSA indexers frozen. 17.5% MFU on an H100
  (8,165 tokens/s, balanced-routing pretraining benchmark).
- [ms-swift / Megatron-SWIFT](https://swift.readthedocs.io/en/latest/BestPractices/Qwen4-MoE-Best-Practice.html):
  FSDP2 with `--experts_impl grouped_mm`, or Megatron with EP8 and
  `--moe_permute_fusion`. Rank-8 LoRA that by default doesn't adapt the
  experts.
- [Unsloth](https://unsloth.ai/docs/models/qwen4/train): single GPU; FP8, NF4
  or GGUF base weights with offloading; packing off for now.

Porting our trainer to Megatron or NeMo would be a large job (custom objectives,
canaries, packed monitoring format). Borrowing their kernels and settings is
the cheaper route, and they are the starting point for multi-GPU work.

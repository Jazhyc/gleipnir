# Qwen4-35B-A3B training: profiling and optimization notes

Status: in progress. Round 1 (2026-12-14) cut an update from 30.0 to 17.2 s
([finding](../findings/systems/qwen4_b200_training_speed.md)); rounds 2 and 3
(2026-12-15) to 7.5 s, about 14% MFU
([finding](../findings/systems/qwen4_b200_training_speed_rounds2_3.md)).
Levers 1 (n-gram table in host memory), 3, 4 (concatenated expert LoRA rather
than SonicMoE) and 5 (FA4 QSA) are done; FP8 GEMM inputs (lever 6, now as
compute rather than memory) and a faster grouped GEMM lead what is left.
Date: 2026-12-13.

## Why optimize now

User direction, 2026-12-13: Qwen 4 is the base for both Gleipnir 2 and
Gleipnir 3. Gleipnir 3 will try many data-generation strategies and scale up to
the larger models in the Qwen 4 family. So training speed-ups made now pay back
over many runs, and faster training means more experiments soon. That makes
deep optimization worth it, including custom kernels. Two consequences:

- **Prefer work that carries over to the larger Qwen 4 models.** Experts,
  hyper-connections and QSA kernels should be written for general shapes, not
  tuned only to the 35B-A3B. Larger models will likely need more than one GPU,
  which brings expert-parallel communication in.
- **Fixed per-run cost matters too.** In the bring-up, a ten-update job took
  818 s, of which 341.5 s was training. The other 476 s went to loading the
  model, the canaries and saving the adapter, and the separate preflight took
  805 s more. That's small next to an epoch but large for short data-generation
  pilots. Cutting it means faster loading, canaries reused from an accepted
  receipt as the 4B recipe does, and keeping one model resident across
  pilots.

## Where we are

The [bring-up](../../experiments/systems/qwen4_training_bringup/README.md#gpu-results-2026-12-13-pod-1k90lbhohmi8rl)
trains at 30.0 s per update of about 131K tokens on one B200, with FLA for Gated
DeltaNet and ART's TileLang QSA kernel
([finding](../findings/systems/qwen4_b200_training_bringup.md)). The 27B takes
27.8 s per update on the same rows with every layer checkpointed, and 25.0 s in
its selected recipe.

MFU here counts 6 × active parameters per token against about 2.25 PFLOP/s
dense BF16 for the B200 and 989 TFLOP/s for the H100:

| Run | Tokens/s per GPU | MFU |
| --- | --- | --- |
| Our 27B recipe, B200 | about 5,200 | about 38% |
| Our Qwen 4 recipe, B200 | about 4,400 | about 3.5% |
| NeMo AutoModel Qwen 4 pretraining, H100 (balanced-routing benchmark) | 8,165 | 17.5% |
| NeMo AutoModel Qwen 4 128K packed SFT, 16 H100 (CP16, EP16) | 3,618 | — |

Qwen 4 needs about 9× fewer FLOPs per token than the 27B, yet trains slightly
slower, so the recipe is about 10× less efficient. At NeMo's 17.5% a B200 would
do about 22K tokens/s, or roughly 6 s per update. That is a baseline to beat,
not a limit (user, 2026-12-14). On one B200 we pay no expert-parallel
all-to-all, skip the frozen base's weight gradients, compute logits only at
decision positions, and route 16K-token packs (about 512 tokens per expert per
layer). After the first round the GEMMs already run at roughly 40–50% of peak
and take 0.26 s of a 2.1 s 16K pack; everything else is overhead. At that GEMM
rate an update's GEMMs alone take about 2 s, so 3–4 s per update (25–35% MFU)
is the target if attention, Gated DeltaNet and the copies come close to their
own costs, and less if freed memory removes recompute.

17.5% is normal for a fine-grained MoE with this shape. The experts are
2048 → 512, so each of the 256 sees about 256 tokens per layer at 8K tokens per
GPU. The hidden size is 2048. Gated DeltaNet, the four hyper-connection
streams, norms, the router, the QSA indexer and the n-gram lookups are
memory-bound and count for little or nothing in MFU. Recompute also isn't
counted.

## First step: profile one update

Profile one packed update on the real model before changing anything. Split
its time by role: routed experts (with routing and permutation), shared expert,
Gated DeltaNet, QSA attention and indexer, hyper-connections, the n-gram block,
LoRA, recompute, and backward. Profile at least a 16K pack and a single 29K row,
and record allocator retries (`torch.cuda.memory_stats()["num_alloc_retries"]`).
The bring-up saw two slow 18–20 s packs near the memory peak, and allocator
retries are the leading suspect.

A new B200 Pod can start warm from
`research/gleipnir/.runpod/caches/qwen4-train-b200-kernels.tar.zst`.

## Levers to test, most promising first

1. **Move the n-gram table off the GPU.** ms-swift keeps it frozen on the CPU by
   default (`NGRAM_EMBEDDING_CPU_OFFLOAD`), and Unsloth memory-maps it and reads
   only the rows a batch uses. That frees about 40 GB. We're at 160 of 178 GiB
   with all 40 layers checkpointed, so the space would go to stored layers, as
   in the 27B recipe (trim, stored attention layers). ms-swift reports a 27%
   faster step with checkpointing off (1.32 → 0.96 s at 2K). More headroom may
   also remove the slow packs.
2. **Trim the last layer.** Only decision positions carry the loss, so the
   last layer can run its query, attention output, MLP and norms at those
   positions alone, as the 4B and 27B recipes do (−5.3% on the 4B;
   [decision](../decisions/systems/b200_bf16_sdpa_training_default.md)). Our
   Qwen 4 recipe doesn't trim yet. Hyper-connections and MTP need checking.
3. **Compile the hyper-connections.** NeMo has a flag for this
   (`model.backend.compile_hc=true`), which suggests they cost real time. We
   run them eagerly.
4. **Expert path.** Measure how routing, permutation and the grouped GEMMs split
   the time (Transformers `grouped_mm` today). Candidates: fused permutation
   (Megatron's `--moe_permute_fusion`) or a fused MoE kernel, first of all
   SonicMoE (see "Custom B200 kernels" below). Activation-side
   expert LoRA tied PEFT's weight delta in BF16 (30.2 vs 30.0 s), but becomes
   necessary with an FP8 base (lever 6).
5. **QSA on FlashAttention 4.** NeMo runs QSA through FA4 with a byte mask
   (`model.backend.attn=fa4`; 2^31 mask entries per call). Compare it with
   TileLang (2.05× dense cuDNN on a 29K row, 0.73× on 16K packs). FA4 made the
   4B's packed BF16 updates 20% faster
   ([finding](../findings/systems/b200_bf16_fa4.md)), though the current 4B
   default uses SDPA.
6. **FP8 base weights, as a memory tool.** They halve the frozen weights from
   about 70 GB to about 35 GB; Unsloth reports 84 → 57 GB peak. Together with
   lever 1 that frees 60+ GB to cut recompute. Serving already uses Qwen 4's FP8
   recipe, so training on the FP8 base would match deployment. Needs a native
   FP8 grouped GEMM (dequantizing per call would bring the cost back), expert
   LoRA on activations, and a parity check against BF16.
7. **Multi-GPU expert parallelism** is how NeMo and Megatron-SWIFT scale (EP4
   to EP16). It matters for a full run, but not for single-GPU efficiency.

## Custom B200 kernels

Judge them by step time, not MFU. MFU's 6 × parameters count assumes full
training. With a frozen base we skip the base weight gradients, so the real
work is about 4 × parameters per token. By the 6× convention a perfect LoRA run
tops out near 67%, and our honest figure is about 2.3%. The trim and
decision-only logits cut real work without raising MFU. On one B200 we also
have no expert-parallel communication, which NeMo's benchmark pays for.

Candidates, in the order the profile is most likely to justify them:

1. **Experts: start from [SonicMoE](https://arxiv.org/abs/2512.14080)** (Tri
   Dao's group, open source, CuTe-DSL). It's built for fine-grained MoE with
   small experts: it fuses the gather and scatter into the grouped GEMMs and
   never stores the per-token, per-expert tensors (45% less activation memory).
   It now runs on B200/B300, 28.7% / 22.1% faster than DeepGEMM forward /
   backward on an OLMoE-sized 7B model
   ([Blackwell post](https://tridao.me/blog/2026/sonicmoe-blackwell/)).
   - Adopt it unchanged first, behind the packing canary and a matched timing.
   - The custom work most worth doing is fusing our rank-8 activation-side
     expert LoRA (`x·A`, then `·B`) into its prologue and epilogue, instead of
     extra launches.
   - Its token-rounding routing changes which experts tokens go to; keep
     Qwen 4's own top-8 routing.
2. **Hyper-connections.** A fused kernel for the four-stream mixing, norm and
   residual, in one pass over memory. It's simple and likely pays off.
3. **QSA.** ART's TileLang kernel pads 8 query heads per KV head to 16, so half
   its work is wasted. A B200-tuned version or FA4's block-sparse path could
   remove that.
4. **Launch overhead.** Bucket pack lengths so CUDA graphs or `torch.compile`
   can capture whole layers.

Gated DeltaNet is a poor target: FlashQLA tied FLA in the bring-up.

**Cautions:**
- **Our kernel record is mixed.** The MXFP8 attention kernels failed numerical
  parity, native FP4 MLPs were 53% slower than BF16, and the Four Over Six FP4
  work failed its compile gates. Every kernel needs the canary and a matched
  end-to-end timing. A fast isolated benchmark proves nothing: TileLang QSA was
  0.73× in isolation and still won end to end.
- **What a run costs.** A full epoch is estimated at 4.5–5 h on one B200
  (about $40–45 at $8.99/h), scaled from the 27B's epoch time. Going from 30 s
  to 10 s per update saves about $30 per run on this model. Gleipnir 2 and 3
  need many runs, and the larger Qwen 4 models cost more per run, which is the
  case for optimizing now ("Why optimize now"). Kernel development needs GPU
  time too.

So: profile, take the memory and overhead levers above, adopt SonicMoE
unchanged, then write our own kernels for whatever still dominates.

## FP4 compute: not expected to help yet

FP4 speeds up matrix multiplies, which aren't the bottleneck at 3.5% MFU. If
they're a quarter of the step, even a perfect 4× saves under 20%. FP4 also adds
activation quantization and block-scale work per call, which is large next to
GEMMs of about 256 tokens × 2048 × 512. Native FP4 MLPs on the 4B were 53%
slower than BF16 ([finding](../findings/systems/b200_fp4_mlp_lora.md)). Revisit
it only if the profile shows matrix multiplies dominate once the overhead is
gone.

## Reference stacks (docs only, not run by us)

- [NeMo AutoModel](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/qwen/Qwen4-35B-A3B):
  Hugging Face models with FSDP2 and EP; LoRA on QSA projections and routed
  experts (EP4 on 4 H100s, 1.21 s per step at 2 × 4,096 tokens per GPU); every
  layer checkpointed; QSA indexers frozen. It's the closest to our stack, so the
  easiest to borrow from, and a short LoRA run on a B200 would give a speed
  reference.
- [ms-swift / Megatron-SWIFT](https://swift.readthedocs.io/en/latest/BestPractices/Qwen4-MoE-Best-Practice.html):
  FSDP2 with `--experts_impl grouped_mm`, or Megatron with EP8 and
  `--moe_permute_fusion`. Rank-8 LoRA that by default doesn't adapt the
  experts. 1.66 s per step at 8K tokens on 8 GPUs (model not stated).
- [Unsloth](https://unsloth.ai/docs/models/qwen4/train): single GPU; FP8, NF4
  or GGUF base weights with offloading; packing off for now. Not built for long
  packed contexts.

Porting our trainer to Megatron or NeMo would be a large job (custom objectives,
canaries, packed monitoring format). Borrowing their kernels and settings is
the cheaper route.

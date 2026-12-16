# Qwen 4 training: BF16 residual stream, the speed options and NVFP4 experts

Status: current.
Date: 2026-12-15 (NVFP4 experts added 2026-12-16)

New Qwen4-35B-A3B training runs set, in `student.training`:

```yaml
residual_stream_dtype: model_dtype     # BF16 stream (user decision)
hyper_connections: fused               # Triton HC read/write (round 4)
qsa_indexer: fused
qsa_attention_backend: fa4_qblock     # FA4, query-blocked kernel on long rows
gated_delta_kernel: cudnn
gated_delta_conv: split
expert_lora_application: fused_concat
dense_lora: fused
gated_norm: compiled
rms_norm: compiled                     # QSA query/key norms (round 4)
router: quack                          # fused MoE router top-k (round 4)
ple: compiled                          # per-layer embedding block (round 4)
moe_combine: compiled                  # shared-expert gate and add (round 4)
expert_gemm: quack                     # QuACK grouped GEMMs, same bits (round 4)
ngram_table: host
stored_layers: true
expert_precision: nvfp4               # NVFP4 routed-expert GEMMs (user, 2026-12-16)
```

Together they cut the ten-update benchmark's train runtime to 79 s on one
B200 (mean of four repeats; 7.5 s per steady update, about 14% MFU at 6 × 3B
active parameters per token), from 298 s for the bring-up arm on round 1's
Pod and 238 s for round 1's selection on round 2's Pod
([finding](../../findings/systems/qwen4_b200_training_speed_rounds2_3.md),
[round 1](../../findings/systems/qwen4_b200_training_speed.md)). The code
defaults stay the bring-up's, so frozen bring-up commands still reproduce.
`gated_delta_conv: split` is bit-identical to Transformers' forward; over four
repeats each its packs ran 1.9% faster and its runs 0.3% (within noise).
`rotary: compiled` and a 5 GiB `stored_layers.reserve_gib` exist but are off:
each sped packs up, neither shortened ten-update runs.

`qsa_attention_backend: fa4_qblock` (round 4, 2026-12-15) runs QSA calls over
more than 16,384 keys (the packs that hold one long row) on the query-blocked
kernel (`gleipnir.kernels.qsa_qblock`) and the rest on FA4: per QSA layer,
forward and backward, 39.8 -> 21.4 ms on a 28.7K-token row and 20.7 -> 13.9 ms
on a 20K row. In three alternating ten-update pairs on Pod `b2h9j70ehcrazz`
it ran 78.3, 81.4 and 79.0 s against 80.1, 87.5 and 83.4 s (mean -4.8%;
steady updates 7.41 against 7.97 s); paired over the same batches on the
resident worker, 2.8% faster. Both arms now warm FA4's configurations on the
first QSA call, and FA4's masks carry a stable compile-cache hash (it had
recompiled every masked kernel in every process).
`rms_norm: compiled` and `router: quack` (round 4, 2026-12-15) together cut
GPU busy time per pack by 4.9% (16K pack, 672 -> 639 ms) and 5.3% (28.7K row,
1,503 -> 1,424 ms), and three ten-update runs took 74.2, 74.0 and 76.2 s
(steady updates 6.63-6.92 s). QuACK's top-k equals softmax, top-8 and
renormalizing (same experts on 16,373 tokens, both logit gradients 0.17%
from FP64). `expert_gemm: quack` (QuACK's grouped GEMMs for the concatenated expert LoRA,
bit-identical to torch's on SM100 and SM103) took the B300's ten updates to
56.1 and 55.9 s (steady 5.0 s). It tunes each GEMM shape once per GPU type
(about 13 minutes in the first run); the B300 tuning file is
`research/gleipnir/.runpod/caches/quack-configs-v2-NVIDIA_B300_SXM6_PC.json`
(copy it to `.cache/kernels/sonic-moe-11d4576/`). On the B200 its gain was
hidden by host stalls.
`hyper_connections: fused` (Triton kernels around the cuBLAS projections,
[`qwen4_hc.py`](../../../src/gleipnir/kernels/qwen4_hc.py)) cut GPU busy time per
pack by a further 3.6% / 2.8% at unchanged peak memory and the ten updates to
57.4, 57.4 and 58.0 s on a B300 (steady 5.16-5.20 s); one read and write is
1.29 -> 1.12 ms at 16K tokens and its stream gradient closer to FP32 than the
compiled path's (0.193 against 0.203%).
`ple: compiled` and `moe_combine: compiled` cut GPU busy time per pack by a
further 2.3% on a B300 and the ten updates to 59.3-60.3 s.
On a B300 (288 GB) the same recipe runs the ten updates in 60.5 s warm, 19%
faster than the B200 at 3% more per hour, mostly because nearly every layer
keeps its activations ([experiment](../../../experiments/systems/qwen4_training_profile/README.md)).
`gc: frozen` exists but is off: neither shortened ten-update runs beyond
their noise.

- **NVFP4 routed experts: user decision, 2026-12-16.** `expert_precision:
  nvfp4` runs the frozen routed experts' forward and input-gradient GEMMs in
  NVFP4 (QuACK block-scaled grouped GEMMs; Four Over Six scales on weights and
  gradients, stochastic rounding for gradients, activation scales calibrated
  once on the longest training example and fixed) and frees the BF16 expert
  weights from the GPU; the LoRA terms stay BF16. Blackwell only (SM100/SM103)
  and only with `expert_lora_application: fused_concat` and `expert_gemm:
  quack`. In the first Gleipnir 2 round, on the same rows and seed as the
  BF16 recipe, it trained a full epoch 12% faster (2,690 against 3,051 s on a
  B300) with the same loss curve and scored 0.9144 macro ID pAUROC@20
  (+0.0046) and 0.8981 Mean-OOD (−0.0002)
  ([finding](../../findings/training/gleipnir2_first_round.md),
  [kernels](../../../experiments/systems/qwen4_training_profile/README.md#round-6-2026-12-16-nvfp4-expert-gemms-b300-au6np3ippwvn6q)).
  Its master-to-serving parity missed the gate narrowly from BF16 merge
  rounding (waived; the same rounding affects every adapter), so check parity
  on each release adapter as usual. The trainer writes the calibrated scales
  to `nvfp4_scales.json`; the B300 GEMM tunings are
  `research/gleipnir/.runpod/caches/nvfp4-configs-v1-NVIDIA_B300_SXM6_PC.json`
  (with `quack-configs-v2-…`, copy both to `.cache/kernels/sonic-moe-11d4576/`).
- **BF16 residual stream: user decision, 2026-12-14.** Under autocast the
  per-layer embedding's gate returned FP32 and the residual stream stayed
  FP32 from layer 2 on. Serving, without autocast, computes a BF16 stream,
  and the user recalls Gleipnir 1 training with one; the user chose BF16 to
  match. It changes the computed model: in four runs each, the BF16 stream
  raises the mean loss of updates 1–5 by about 0.016 and overlaps the FP32
  stream over updates 6–10. FP8 is not a stream option; it stays a later
  lever for GEMM inputs, with its own quality check.
- **Same model, faster:** compiled hyper-connections and norms, the fused
  indexer (FP32 scores, exact tie-broken top-k; under FA4 the same set
  without sorting), fused dense and concatenated expert LoRA, the split GDN
  convolution, the host n-gram table and stored layers each compute what the
  path they replace computes, at least as close to an FP32 reference.
- **New kernels:** FA4 for QSA and cuDNN for Gated DeltaNet match the
  replaced kernels' isolated error (Flex/TileLang, FLA). The query-blocked
  QSA kernel matches FA4 (output 0.15%, dq 0.6%, dk 0.4% relative, the
  BF16 level of FA4 against ART's gather kernel) and an FP32 reference.

**Before a release run.** Gleipnir 1's BF16/FA4 cell passed its parity checks
and still lost 4.2 ID and 3.4 OOD macro pAUROC@20
([decision](b200_bf16_sdpa_training_default.md)), so new attention kernels
(FA4 and query-blocked QSA, cuDNN GDN) and a new stream precision are cleared for release
training only by a trained and evaluated comparison against the bring-up path
(TileLang QSA, FLA GDN, FP32 stream) on the same rows and seed. **Cleared
2026-12-16**: on the full Gleipnir 1 data at seed 0 the recipe scored 0.9098
macro ID pAUROC@20 against the bring-up path's 0.9107, score correlation 0.996
([finding](../../findings/training/gleipnir2_first_round.md)).

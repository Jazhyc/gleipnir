# Qwen 4 training: BF16 residual stream and the speed options

Status: current.
Date: 2026-12-15

New Qwen4-35B-A3B training runs set, in `student.training`:

```yaml
residual_stream_dtype: model_dtype     # BF16 stream (user decision)
hyper_connections: compiled
qsa_indexer: fused
qsa_attention_backend: fa4
gated_delta_kernel: cudnn
gated_delta_conv: split
expert_lora_application: fused_concat
dense_lora: fused
gated_norm: compiled
ngram_table: host
stored_layers: true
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
`rms_norm: compiled`, `rotary: compiled` and a 5 GiB `stored_layers.reserve_gib`
exist but are off: each sped packs up, none shortened ten-update runs.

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
  replaced kernels' isolated error (Flex/TileLang, FLA).

**Before a release run.** Gleipnir 1's BF16/FA4 cell passed its parity checks
and still lost 4.2 ID and 3.4 OOD macro pAUROC@20
([decision](b200_bf16_sdpa_training_default.md)), so new attention kernels
(FA4 QSA, cuDNN GDN) and a new stream precision are cleared for release
training only by a trained and evaluated comparison against the bring-up path
(TileLang QSA, FLA GDN, FP32 stream) on the same rows and seed. Until then
these options serve development and pilot runs.

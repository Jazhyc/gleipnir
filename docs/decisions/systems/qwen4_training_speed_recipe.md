# Qwen 4 training: BF16 residual stream and the speed options

Status: current.
Date: 2026-12-14

New Qwen4-35B-A3B training runs set, in `student.training`:

```yaml
residual_stream_dtype: model_dtype     # BF16 stream
hyper_connections: compiled
qsa_indexer: fused
expert_lora_application: fused_activations
qsa_attention_backend: flex_tilelang
```

Together they cut the ten-update benchmark's train runtime from 298 s to
177 s on one B200 (29.3 → 17.2 s per update, peak 160 → 142 GiB;
[finding](../../findings/systems/qwen4_b200_training_speed.md)). The code
defaults stay the bring-up's (`autocast`, `eager`, `reference`,
`weight_delta`, `sdpa`), so frozen bring-up commands still reproduce.

- **BF16 residual stream: user decision, 2026-12-14.** Under autocast the
  per-layer embedding's gate returned FP32 and the residual stream stayed
  FP32 from layer 2 on. Serving, without autocast, computes a BF16 stream,
  and the user recalls Gleipnir 1 training with one; the user chose BF16 to
  match. It changes the computed model: in four runs each, the BF16 stream
  raises the mean loss of updates 1–5 by about 0.016 and overlaps the FP32
  stream over updates 6–10. FP8 is not a stream option; it stays a later
  lever for GEMM inputs and frozen base weights, with its own quality check.
- **Compiled hyper-connections, fused indexer, fused expert LoRA** compute
  the same model, each at least as close to an FP32 reference as the path it
  replaces. The fused indexer ranks in FP32 with an exact tie-broken top-k, so
  it matches the FP32 selection where BF16 scores picked a different set in
  10% of rows.
- **Flex QSA** runs each QSA call on FlexAttention or on ART's TileLang
  kernel, whichever a measured cost model says is faster; its isolated error
  equals TileLang's.

**Before a release run.** Gleipnir 1's BF16/FA4 cell passed its parity checks
and still lost 4.2 ID and 3.4 OOD macro pAUROC@20
([decision](b200_bf16_sdpa_training_default.md)), so a new attention kernel
and a new stream precision are cleared for release training only by a trained
and evaluated comparison against the bring-up path (TileLang QSA, FP32 stream)
on the same rows and seed. Until then these options serve development and
pilot runs.

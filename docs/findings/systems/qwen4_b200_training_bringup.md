# Qwen4-35B-A3B packed LoRA training on one B200

Status: completed.
Date: 2026-12-13

The Qwen 4 recipe trains on one B200: 320 rows, ten updates, about 30 s per
update of 132K tokens at 160 GiB peak, with losses of 0.26–0.30 on every
kernel path ([experiment](../../../experiments/systems/qwen4_training_bringup/README.md#gpu-results-2026-12-13-pod-1k90lbhohmi8rl)).

- **Kernels.** OpenPipe ART's TileLang sparse QSA kernel is kept (−13% per
  update). It is slower than dense masked cuDNN on packs of short rows (0.73×
  at 16K) but 2.05× faster on a single 29K row, where masked cuDNN costs five
  times its 16K cost; it also avoids rare 18–20 s packs that masked SDPA hit
  near the memory peak (cause unmeasured). FlashQLA is not faster than FLA for
  Gated DeltaNet, and applying the rank-8 expert LoRA to activations ties
  PEFT's weight delta (1 GiB less memory), so neither is kept.
- **BF16 parity.** Packed and separate forwards differ by a readout KL of
  0.03–0.05 because the router amplifies 4e-3 kernel differences into 4–7%
  MoE output changes; one-ulp noise in one layer does the same. The packing
  and FlashQLA canaries therefore keep exact isolation checks but cannot pass
  loss and gradient parity; the user waived those for this bring-up and
  judged the paths by their ten-update losses instead.
- **cuDNN 9.24.** Masked SDPA backward at head dim 256 returns NaN below about
  124 tokens; short masked calls go to the memory-efficient kernel.
- **PEFT experts.** The weight-delta path saves the adapted expert weights
  (1.5 GB per layer) for backward, so Qwen 4's canaries run in checkpointed
  training mode.
- **Adapters.** LoRA covers all 30 Gated DeltaNet layers' projections, which
  Gleipnir v1 left out.

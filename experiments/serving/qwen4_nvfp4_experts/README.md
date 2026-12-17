# NVFP4 routed experts for Gleipnir 2 35B

Started 2026-12-17 at the user's request, after Red Hat's NVFP4 build of the
base model ran the 96 agent trajectories 1.23× faster than the FP8 checkpoint
on the same nightly, about 80% of it from the NVFP4 expert GEMMs
([speed check](../../evaluation/qwen4_ood/README.md#nvfp4-experts-speed-check-designed-2026-12-17-before-running)).

- **Hypothesis.** Serving the candidate (`nvfp4-lr5e-5-s2`, trained with
  NVFP4 expert GEMMs) with NVFP4 routed experts keeps its ID quality and
  gives most of that speedup.
- **Export** ([`export.py`](export.py), library
  [`gleipnir.adapters.qwen4_nvfp4`](../../../src/gleipnir/adapters/qwen4_nvfp4.py)).
  The merged BF16 checkpoint's experts, quantized with training's own NVFP4
  quantizer (Four Over Six block scales, one tensor scale per layer and
  projection) and training's calibrated activation scales
  (`causal_adapter/nvfp4_scales.json`), written in compressed-tensors'
  `nvfp4-pack-quantized` layout per expert, as Red Hat's checkpoint is;
  everything else stays BF16. Training added the LoRA term in BF16 beside
  NVFP4 *base* weights; the export quantizes base plus update, so the receipt
  records, per layer, how much of the update survives (`kept`: 1 all, 0 none)
  and the reconstruction error.
- **Next, one step at a time with the user:** ID quality against the BF16
  merge's predictions, and speed on the 96 trajectories.

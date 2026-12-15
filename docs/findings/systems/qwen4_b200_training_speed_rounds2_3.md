# Qwen4-35B-A3B LoRA training: 3× faster again on one B200

Status: completed.
Date: 2026-12-15

Two more rounds cut the ten-update benchmark (320 rows, about 132K tokens per
update) from 238 s to 79 s of train runtime on one B200 (mean of four
repeats), 21.6 to 7.5 s per steady update, about 14% MFU at 6 × 3B active
parameters per token
([experiment](../../../experiments/systems/qwen4_training_profile/README.md#rounds-2-and-3)).
Round 1's selection ran 238 s on this Pod against 177 s on round 1's, so the
gains are measured within one Pod.

- **What helped, applied in turn:** fused dense LoRA and a compiled gated norm
  (238 → 149 s), QSA on FlashAttention 4 with a bit-packed selection mask
  (→ 118 s), cuDNN's Gated DeltaNet kernels (→ 109 s), expert LoRA
  concatenated into the frozen expert GEMMs (→ 102 s), the n-gram table in
  pinned host memory with a GPU gather and keeping as many layers' activations
  as memory allows (→ 81 s), an exact top-k set kernel for the QSA indexer and
  two small fixes (→ 78 s), and a split GDN convolution that drops the
  copies around the GDN kernel (bit-identical; packs 1.9% faster over four
  repeats, runs within noise at 79.4 against 79.6 s). Each passed an
  isolated check against an FP32 or FP64 reference first.
- **Memory buys speed.** Moving the 38 GiB table off the GPU let packs of up
  to 16K tokens keep the activations of most or all 40 layers instead of
  recomputing them. Rows longer than 16K tokens (54% of the benchmark's
  tokens) still keep only 16–26 layers.
- **Where a 16K pack's 0.70 s goes now:** dense GEMMs 0.17 s at about 78% of
  peak, the expert grouped GEMMs 0.14 s at 30–50% (torch's CUTLASS kernel; 31–52%
  even with uniform routing), the four-stream hyper-connections about 0.10 s
  (close to memory-bound), copies and casts 0.11 s, GDN and its convolution
  0.05 s, FA4 0.03 s.
- **Not kept:** FlashQLA, quack's grouped GEMMs, a fused router kernel, two
  fused hyper-connection kernels (slower than Inductor's), autotuned
  compilation and checkpointed hyper-connection reads. Compiled norms and
  rotary embedding and a smaller memory reserve sped packs by 1–8% but did not
  shorten ten-update runs; they stay available, off.
- **Noise.** Off-pack stalls of 1–4 s make repeats of one arm differ by up to
  8 s, so effects of 1–2% need three or more repeats per arm.
- **Losses** stay at 0.29–0.32 over updates 1–5 and 0.26–0.28 over 6–10.
  Repeats of identical code differ by up to 0.017, so the band cannot
  separate changes smaller than that, and FA4 shows no consistent shift. FA4
  QSA, cuDNN GDN and the BF16 stream need a trained and evaluated comparison
  before a release run
  ([decision](../../decisions/systems/qwen4_training_speed_recipe.md)).
- **Left:** MXFP8 expert and dense GEMMs (torch 2.14's rowwise FP8 grouped
  GEMM has no SM100 kernel; MXFP8 needs per-group 128-row scale layouts) as an
  option with its own quality check (torchao's MXFP8 MoE training path builds
  those layouts; it is not in the lock); a better BF16 grouped GEMM; the
  expert LoRA's rank-8 grouped products; per-layer memory for long rows.

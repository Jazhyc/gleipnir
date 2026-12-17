# Qwen 4 training speed, round 4: B300 and fused kernels

Status: completed.

Date: 2026-12-15. One B200 (`672oj5zkf0pf2y`, then `b2h9j70ehcrazz`) and one
B300 (`yi3tphrlsxvub8`) on Runpod; record and receipts in the
[experiment](../../../experiments/systems/qwen4_training_profile/README.md)
(round 4 sections) and `results/qwen4_training_profile/round4/`.

**Result.** The ten-update benchmark (1.32M tokens) runs in 55.2-55.6 s on a
B300, steady updates 4.93 s (26.7K tokens/s, about 21% MFU at 6 x 3B active
parameters per token), against 74.8 s and about 7.4 s on a B200 with the
round-3 recipe. Losses stay in the run-to-run band throughout.

| Step | Ten updates | Steady update |
| --- | --- | --- |
| B200, round-3 recipe | 74.8 s | ~7.4 s |
| + query-blocked QSA (`fa4_qblock`), compiled QSA norms, QuACK router | 74.8 s | 6.6-6.9 s |
| same on a B300 (34-40 of 40 layers stored) | 60.5 s | 5.47 s |
| + compiled PLE and MoE combine, indexer lookup | 59.3-60.3 s | 5.36-5.44 s |
| + fused hyper-connections | 57.4-58.0 s | 5.16-5.20 s |
| + QuACK expert GEMMs | 55.9-56.1 s | 5.00 s |
| + gathered expert weight gradient | 55.2-55.6 s | 4.93 s |

- **B300 over B200:** 19% faster at 3% more per hour, mostly because the
  288 GB device keeps nearly every layer's activations, plus a 1,100 W power
  limit; its host showed no stalls.
- **Stalls on the B200 host** were waits on the NVIDIA driver's
  resource-manager lock (held about 4.2 s at a time, shared by the host's
  eight GPUs), not anything the options did; their holder is not visible from
  a container.
- **Exactness:** QuACK GEMMs and the gathered gradient are bit-identical to
  torch; every compiled or fused replacement is at least as close to an FP32
  run of the eager code as the eager code. One pack's loss still moves by up
  to 0.025 under such changes (routing and the PLE gate's ill-conditioned
  gradient amplify rounding), so single-pack gradient comparisons cannot show
  exactness.
- **Not adopted:** SonicMoE as a whole (no per-expert LoRA), FP8/MXFP8
  expert GEMMs (LoRA and quantization overheads cancel the gain), ART's fused
  hyper-connection kernels and TileLang QSA (slower than ours), compiled
  rotary, grouped dense LoRA, CUDA graphs (1.5% GPU idle).
- **Remaining headroom** is a tail: long-row attention about 6-7% (a
  CuTe-DSL sparse kernel), eager glue 2-4%, dense LoRA about 1%, recompute
  under 1%; the large GEMMs run at 75-80% of peak.

The release caveat of the [recipe decision](../../decisions/systems/qwen4_training_speed_recipe.md)
stands: new kernels need one trained and evaluated comparison against the
bring-up path before a release run.

# Qwen4-35B-A3B LoRA training: 41% faster on one B200

Status: completed.
Date: 2026-12-14

Five changes cut the ten-update benchmark (320 rows, about 132K tokens per
update) from 298 s to 177 s of train runtime, 29.3 to 17.2 s per steady
update, and peak memory from 160 to 142 GiB
([experiment](../../../experiments/systems/qwen4_training_profile/README.md#results)).
Repeats agree within 0.5 s.

- **The profile.** On a 16K pack, a third of GPU time was copies and casts:
  PEFT building `W + sBA` for all 256 experts, the frozen experts' weight
  gradient, and FP32 casts of the residual stream. The grouped expert GEMMs
  were 1 ms of 3.67 s. The QSA indexer cost as much as the experts, because
  it scored in BF16, ran a full sort, and ran again in the checkpoint
  recompute.
- **What helped, per 16K pack, applied in turn (3.62 s before):** compiled
  hyper-connections (−0.54 s), a fused FP32 indexer with exact top-k and
  replayed routes (−0.53 s), a BF16 residual stream (−0.11 s), a fused expert LoRA function
  that skips the frozen weights' gradient (−0.36 s), and FlexAttention over a
  block-sparse selection mask for packs where it beats TileLang (−0.37 s).
  Each passed an isolated check against an FP32 reference.
- **Flex against TileLang** depends on the call: 2.7× faster on a 16K pack of
  short rows (selection covers few 128×128 tiles), 3.5× slower on one 29K row
  (it covers nearly all). A cost model per call (13 µs per tile vs 3.2 µs per
  query) picks the kernel; splitting one call between them was slower.
- **The BF16 stream raises the first five updates' loss** reproducibly:
  0.304–0.307 in four runs against 0.279–0.298 in four FP32-stream runs. Over
  the last five the two overlap (0.262–0.274 against 0.269–0.275), which fits
  a higher starting loss more than slower learning. Selected by the
  user ([decision](../../decisions/systems/qwen4_training_speed_recipe.md));
  release training waits on an evaluated comparison, as does Flex QSA.
- **Left:** TileLang QSA (0.59 s per 16K pack), remaining copies (0.42 s),
  FLA (0.30 s) and launch overhead on short packs; the n-gram table and the
  last-layer trim are untested.

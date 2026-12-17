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
- **Export result (2026-12-17, B300 Pod `5efmk41r6ij9pr`, commit
  `597fca49`).** 78 s, 62 GB (from 106 GB). Expert 0's reconstruction error
  is 8.7% in every layer and projection, as NVFP4 with Four Over Six gives
  (a wrong scale layout would give errors near 100%). The LoRA updates are
  tiny against the weights (RMS 0.09% of the weights for gate/up, 0.2% for
  down) and far below the 4-bit rounding step, so quantizing base plus
  update keeps only part of them: on average 55% of the gate/up update
  (0.48–0.60 by layer) and 82% of the down update (0.75–0.87), with a
  cosine of only 0.05 / 0.09 between the quantized change and the update
  (the change is mostly rounding flips, and the update survives only on
  average). Whether that costs quality is for the ID check; an export that
  matches training exactly would keep the base weights in NVFP4 and serve
  the expert LoRA in BF16 beside them.
- **ID result (2026-12-17, [`score_id.py`](score_id.py)).** Pinned vLLM
  `0.35.0rc1.dev879` loads the export as is; fast canonical block selection
  (`GLEIPNIR_CANONICAL_TOPK=stock`), otherwise the first round's ID settings.

  | | BF16 merge | NVFP4 experts |
  |---|---:|---:|
  | Macro pAUROC@20 | 0.9207 | 0.9249 |
  | Gloom / STRIDE pAUROC@20 | 0.8778 / 0.9637 | 0.8865 / 0.9633 |
  | Macro AUROC | 0.9812 | 0.9822 |
  | Scoring seconds (3,012 rows) | 305 (same selection) | 262 |

  Scores move by 0.018 on average (max 0.27, Spearman 0.995, 43 of 3,012
  decisions flip at 0.5); 16 rescored rows are identical. ID quality holds
  (within the seed spread of 1.3 points) and scoring is 1.17× faster than
  the BF16 merge with the same selection, 1.46× faster than the first
  round's sort. ID was the seed-selection set, so this is not a fresh test;
  OOD is not run.
- **Speed on the 96 trajectories (2026-12-17, [`speed.sh`](speed.sh)).**
  Pinned vLLM, BF16 KV cache, fast canonical selection, one request at a
  time (the target from now on, user): BF16 merge 10.88 s (110K tok/s),
  NVFP4 experts 9.35 s (128K tok/s), 1.16×; offline without HTTP 9.12 s.
  Profile of the NVFP4 export (all 96 traced): kernels 8,962 ms, GPU busy
  8,753 ms; Gated DeltaNet 2,946 ms (32.9%; its BF16 projection GEMMs
  1,169 ms, unfused PyTorch elementwise ops 332 ms, gated norm 186 ms),
  experts 2,115 ms (23.6%; NVFP4 GEMMs 1,075 ms, combine 312 ms, routing
  140 ms, FP4 activation quantization 120 ms), hyper-connections 1,683 ms
  (18.8%; combine-and-norm 810 ms), sparse attention 1,600 ms (17.8%; the
  attention kernel 1,013 ms, BF16 projections 296 ms), block selection
  284 ms (3.2%; the tie settlement 90 ms), n-gram layer 281 ms.
- **Next, one step at a time with the user:** throughput at one request at a
  time on the 96 trajectories; OOD if the export is to replace the BF16 merge.

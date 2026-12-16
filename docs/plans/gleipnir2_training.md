# Gleipnir 2 first training round: LR screen and BF16 baseline

Status: done 2026-12-16 ([experiment](../../experiments/training/gleipnir2_first_round/README.md),
[finding](../findings/training/gleipnir2_first_round.md)): the optimized recipe
matched the bring-up path and 5e-5 stayed. Planned 2026-12-15 (funding applied
for and expected, so runs went ahead).

Date: 2026-12-15.

## Hardware

Train on one Runpod **B300 SXM6** (user, 2026-12-15). On the ten-update
benchmark it is 19% faster than a B200 for about 3% more per hour, mostly
because its 288 GB keep nearly every layer's activations
([finding](../findings/systems/qwen4_training_speed_round4.md)). Restore the
B300 compiler caches from
`research/gleipnir/.runpod/caches/qwen4-train-b300-kernels-2026-12-15-r4.tar.zst`
(with the QuACK B300 tuning file); never the B200 archives' FA4 objects, which
fail on SM103. Pods carry no volume, so pull adapters right after each run.

## Recipe

The [speed recipe](../decisions/systems/qwen4_training_speed_recipe.md) with
the BF16 residual stream, otherwise the Gleipnir 1 training contract as for the
4B and 27B: AdamW, linear schedule, 3% warmup, logical batch 32, one epoch,
final checkpoint. At the benchmark's 26.7K tokens/s an epoch of the 75.9M-token
Gleipnir 1 set takes about 47 minutes (about $8); long rows are slower than the
benchmark's average, so expect somewhat more.

## Evaluation

ID only: the 3,012-row CoT-removed ID development set, macro and per-source
pAUROC@20, AUROC, Brier, calibration and score ties. **The OOD suite is not
consulted in this round** (user, 2026-12-15). Scoring uses the vLLM build that
scored the unadapted model (`0.35.0rc1.dev879+g926d5b192`, BF16 weights and KV
cache, one sequence at a time, token ids, canonical block selection; its
[experiment](../../experiments/evaluation/qwen4_ood/README.md)).

**Prerequisite.** No Qwen 4 adapter had been merged or served. The adapter
covers the routed experts and Gated DeltaNet, which vLLM's LoRA support does
not reach, so it is merged into a BF16 checkpoint, with master-to-serving
parity on a few rows before any scoring. Run in the
[experiment](../../experiments/training/gleipnir2_first_round/README.md).

## Order: stability first, then the learning rate

1. **Fast recipe and bring-up path at 5e-5, seed 0**, same rows. This tests
   whether the training optimizations change quality before anything is built
   on them. The fast run is also the screen's 5e-5 arm and the BF16 baseline
   for later precision arms (FP4 MLP weights quantized as serving will quantize
   them, after vLLM 0.36). The bring-up path was about 5x slower on the
   benchmark (298 s against 55 s for ten updates): roughly four hours on a
   B300, about $37. It has run only on a B200, so check its TileLang QSA kernel
   builds for SM103 first, or run it on a B200.
2. **If the two agree within seed spread** (4B seeds moved ID by up to about
   0.02; Gleipnir 1's FA4 cell lost 0.042), run **2e-5 and 1e-4** on the fast
   recipe (user, 2026-12-15). If they disagree, find the cause before the
   screen: a faulty kernel would contaminate every arm.
3. **Select on ID** with a rule frozen before step 2: a rate replaces 5e-5 only
   by a margin beyond seed spread, and a close call gets a second seed rather
   than a pick.

Why these rates: all released monitors used 5e-5, chosen for the 4B and
carried unswept to the 27B; the only screen (4B, one seed, older data)
preferred 2e-5 by 0.024 ID, within seed spread
([finding](../findings/training/monitoring_lr_sweep.md)). Qwen 4's adapter
differs (rank-8 experts that each see 8 of 256 tokens, rank-128 dense layers,
adapted Gated DeltaNet; hyper-connections stay frozen).

Step 1 also serves as the release clearance the
[recipe decision](../decisions/systems/qwen4_training_speed_recipe.md) requires
(a trained and evaluated comparison against the bring-up path on the same rows
and seed). Its kernel effect should not depend on the rate, so it stands if
the screen selects another.

# Gleipnir 2 first training round: LR screen and BF16 baseline

Status: planned, not launched. Training starts in the next session (user,
2026-12-15); the run's experiment README freezes its data, prompts and
selection rule before launch.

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

## Learning-rate screen

All released monitors used **5e-5**, chosen for the 4B and carried unswept to
the 27B; the only screen (4B, one seed, older data) preferred 2e-5 by 0.024 ID,
within seed spread ([finding](../findings/training/monitoring_lr_sweep.md)).
Qwen 4's adapter differs (rank-8 experts that each see 8 of 256 tokens,
rank-128 dense layers, adapted Gated DeltaNet and hyper-connections), so screen
**2e-5, 5e-5 and 1e-4** at seed 0 (user, 2026-12-15).

- **Selection** on the ID development set only (macro pAUROC@20), frozen before
  the runs; OOD is reported for all three, never used to choose.
- Seeds moved 4B scores by up to about 0.02 ID and 0.035 OOD, so the screen
  rules out clearly worse rates; a close call needs a second seed rather than
  a pick.
- **The 5e-5 run is also the BF16 quality baseline** for later precision arms
  (FP4 MLP weights quantized as serving will quantize them, after vLLM 0.36),
  and the fast-recipe half of the release comparison below.

## Release clearance

The new kernels and the BF16 stream are cleared for release training only by a
trained and evaluated comparison against the bring-up path (TileLang QSA, FLA
GDN, FP32 stream) on the same rows and seed
([decision](../decisions/systems/qwen4_training_speed_recipe.md)). Run that arm
at the selected rate. The bring-up path was about 5x slower on the benchmark
(298 s against 55 s for ten updates), so it takes roughly four hours on a B300.

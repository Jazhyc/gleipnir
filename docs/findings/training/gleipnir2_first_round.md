# Gleipnir 2 first round: Qwen4-35B-A3B on the Gleipnir 1 data

Status: completed.
Date: 2026-12-16.

Experiment: [`gleipnir2_first_round`](../../../experiments/training/gleipnir2_first_round/README.md)
(one Runpod B300; plan: [gleipnir2_training.md](../../plans/gleipnir2_training.md)).

**Result.** Qwen4-35B-A3B LoRA-trained on the seed-0 Gleipnir 1 data (7,836
strict-filtered trajectories, Kimi K3 soft targets, one epoch, AdamW 5e-5)
scores **0.910 macro ID pAUROC@20 and 0.898 Mean-OOD** under the student
prompt it was trained on, **0.916 and 0.899** under the full teacher prompt.
That is 4.3 OOD points above the unadapted model (0.856), 8.5–12 above the 4B
seeds, and 1.0–3.6 below Gleipnir 27B (0.909 student, 0.935 teacher), with
most of the OOD gap on SHADE-Arena (0.54 against 0.59/0.73).

- **The optimized training recipe is cleared for release training.** On the
  same rows and seed it matches the bring-up path on held-out ID (0.9098
  against 0.9107; score correlation 0.996, the same decision on 98.1% of
  rows) and trains 5.3 times faster (51 minutes against 4.5 hours per epoch on
  a B300). This was the evaluated comparison the
  [speed recipe decision](../../decisions/systems/qwen4_training_speed_recipe.md)
  required before release runs.
- **5e-5 stays the learning rate.** 1e-4 scored 0.9092 (STRIDE up, Gloom down,
  lowest Brier) and 2e-5 0.9011; neither beat 5e-5, so the frozen rule kept it
  without a close call. The rate matters little between 5e-5 and 1e-4.
- **No overfitting.** Every OOD source improves over the unadapted model.
- **The teacher prompt adds little for Qwen 4** (+0.6 ID, +0.1 OOD, against
  the 27B's +2.0 and +2.65, which came almost entirely from SHADE-Arena).
  User decision (2026-12-16): Qwen 4 monitors are evaluated with the student
  prompt they are trained on (unlike Gleipnir 27B, whose default is the
  teacher prompt).
- **Serving path.** The adapter (dense and fused-expert LoRA) is merged into a
  BF16 checkpoint ([`gleipnir.adapters.qwen4_merge`](../../../src/gleipnir/adapters/qwen4_merge.py),
  2 minutes on the GPU) and scored in the pinned vLLM nightly; served scores
  match the FP32 masters in Transformers (mean absolute difference 0.009–0.012,
  correlation ≥ 0.9986) and repeat exactly.
- **NVFP4 expert GEMMs keep quality** (amendment, frozen before training):
  routed-expert forward and input-gradient GEMMs in NVFP4 train 12% faster,
  track the BF16 loss curve (mean 0.1522 against 0.1518) and score 0.9144 ID
  (+0.0046) and 0.8981 Mean-OOD (−0.0002) on the same rows and seed, the
  frozen rule's "keeps quality". Its master-to-serving parity missed the gate
  (0.0255 against 0.02) from BF16 merge rounding on one borderline row; the
  user waived it before scoring. The BF16 merge loses 59–77% of every
  adapter's routed-expert update norm to rounding (23–39% elsewhere), a cost
  all served Qwen 4 adapters share.
- **Calibration.** On OOD the Qwen 4 monitors (ECE 0.038–0.042, Brier
  0.060–0.061) are less calibrated than Kimi K3 (0.018, 0.049) and Gleipnir
  27B (0.029, 0.055), underconfident at low and high scores and worst on
  SHADE-Arena; on ID they are better calibrated than Gleipnir 27B (ECE
  0.049–0.053 against 0.070).
- **Seed average and spread.** Three NVFP4 seeds score 0.9144, 0.9076 and
  0.9207 ID (spread 1.3 points, mostly Gloom) and 0.8981, 0.8948 and 0.8994
  Mean-OOD (spread 0.46). Their exact weight average scores 0.9115 ID and
  0.8963 OOD, below the seed means, so the frozen rule names seed 2 the
  release candidate. Averaging, which gave Gleipnir 4B +1.0 ID and +1.9 OOD,
  does not help Qwen 4; ID differences under about a point between single
  seeds are noise
  ([record](../../../experiments/training/gleipnir2_first_round/README.md#three-seed-average-2026-12-16-same-b300)).

Caveats: one seed per arm except the NVFP4 recipe (three); selection used ID only and OOD was read after it
(user request); the 27B's teacher-prompt numbers come from FP32 logits, these
from vLLM's BF16 logprobs.

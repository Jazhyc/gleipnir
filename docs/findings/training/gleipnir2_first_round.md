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

Caveats: one seed per arm; selection used ID only and OOD was read after it
(user request); the 27B's teacher-prompt numbers come from FP32 logits, these
from vLLM's BF16 logprobs.

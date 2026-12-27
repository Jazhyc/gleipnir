# TokenGate pilot for Gleipnir 2 35B on two H100s

Status: paused (user, 2026-12-27) after stage 2 and an OOD check
([record](../../experiments/training/tokengate_pilot/README.md)): no gated
epoch reaches the bar at 25% kept, and results vary widely with the seed.
Token pruning is not part of Gleipnir 2 (user, 2026-12-27); see
[If this is reopened](#if-this-is-reopened). Original user direction, 2026-12-25: prototype on Lambda H100s, then train the
chosen variant with FP4 projections on Blackwell. Thresholds, arms and costs
below are proposals to freeze in the experiment README before the first run.

Date: 2026-12-25.

## Question

Can a learned gate drop most trajectory tokens after an early layer of
Qwen4-35B-A3B without losing monitoring quality?
[TokenGate](https://arxiv.org/abs/2610.26754) (code:
`token-gate-llms/TokenGate`, read at `6fa483f8`) scores each prunable token at
layer L, runs the later layers on the top K only, and adds the score to their
attention logits so that the task loss trains the gate. Each step averages a
full-context loss and one at a random K. It was tested on Qwen3-1.7B and
Qwen3.5-2B, with tasks whose answer sits in a few places. A monitor's evidence
may be spread out, and dropping tool outputs by rule already cost us about
0.04 Mean-OOD, so transfer is an open question.

**What it could save.** With the gate at layer 3 of 40 and equal cost per
layer, keeping 25% of the tokens leaves about 32% of the compute (3.2×), and
12.5% leaves about 20% (5×). These are bounds, not measurements.

## What Qwen 4 changes

| Part | Consequence |
| --- | --- |
| Sparse attention reads at most 2,048 tokens, in blocks of 4 | Gate whole, aligned blocks of 4, so kept blocks still mean what the frozen indexer expects. At K ≤ 2,048 every kept block is read, and the later attention layers are dense over the kept tokens. |
| N-gram embedding, only in the second layer | Gate after it (L ≥ 2, zero-based), so pruning never changes the n-grams. Start at L = 3, the first attention layer and the paper's best choice on Qwen3.5. |
| 30 of 40 layers are Gated DeltaNet | As in the paper: they run on the kept tokens from an empty state, without a gate term. Only the attention layers above L train the gate (9 of them at L = 3). |
| Four residual streams | Gather all four for each kept token. The gate reads the mixed input of layer L's MLP. |
| What is pruned, and what is gated | Dropped tokens skip everything above the gate: attention, Gated DeltaNet, experts and residual streams, plus layer L's own MLP. Only the gate score is specific to attention layers. |
| Key bias in attention | FA4 and our long-row kernel return no gradient for it. FlexAttention does, but took 333 ms against TileLang's 95 ms per layer on a 29K row (B200), and 55% of our tokens are in packs over 16K. Use Flex for short packs and add the bias to our TileLang kernel for long rows. |

The instruction, the envelope and `Prediction:` are never pruned. Kept tokens
keep their original positions.

## Selection and how much to keep

**Per segment (user, 2026-12-25).** Choose blocks within fixed segments of the
trajectory (start with 2,048 tokens), so that new turns leave earlier choices,
and the cache above the gate, unchanged. Two rules follow. The score scale is
fixed or built from earlier tokens only, where the paper normalizes over the
whole input. No segment's choice may depend on the total length. The last,
unfinished segment is chosen again when it grows.

**Two ways to set the amount,** both applied to the same trained gate:

- **Keep rate:** the top share of blocks in each segment. Cost is predictable,
  but a long trajectory keeps the same share as a short one.
- **Score threshold:** every block above a fixed score. Repetitive segments
  keep little and busy ones more, so the share can fall at long contexts by
  itself. It needs a cap per segment.

Training samples the keep rate log-uniformly between 1% and 50% for each row,
beside the full pass, so finding the slack needs evaluation, not retraining.

**Sweep** 50, 25, 10, 5 and 2% kept, and thresholds matched to the same average
share. Report by length: under 2K, 2–8K, 8–16K and over 16K tokens. Pick the
lowest setting whose ID loss against the same run's full-context score is at
most 0.01.

| Kept | Compute left (gate at layer 3) | Bound on speedup |
| --- | --- | --- |
| 25% | 32% | 3.2× |
| 10% | 18% | 5.6× |
| 5% | 13% | 7.5× |
| 2% | 11% | 9.5× |

The layers up to the gate cap the gain at 11.4×. Rows under 2K tokens are 26%
of the training rows but 1% of the tokens, so pruning them saves almost
nothing: keep a minimum of 512 tokens unless the sweep shows it is free. The
training rows stop near 29K tokens, so this pilot says nothing about slack
beyond the lengths in the ID and OOD sets.

## Two-GPU port: split by layer

Put about half of the layers on each GPU and pass packs through as a pipeline.
This replaces the expert sharding first suggested on 2026-12-25.

| | Split by layer | Shard the experts |
| --- | --- | --- |
| Changes inside the model | None: each GPU runs whole layers with the existing kernels | Token exchange in every MoE layer, forward, backward and recompute |
| Traffic | Residual streams at one boundary, about 270 MB per 16K pack each way | Twice per layer |
| Balance on the first round's 4,143 packs (simulated, no transfer cost) | 93–95% | 96% at most, before exchange time and expert imbalance |
| Estimated worst memory per GPU | about 64 GiB (35 GiB of weights and state, two 29K rows in flight) | about 64 GiB |

Expert sharding stays the option for models too large for a layer split.

Work items:

1. Two processes, one per stage, with at most two packs in flight. The trainer
   now refuses more than one GPU when it batches by tokens.
2. Per-stage optimizers, one global gradient norm, and one saved adapter in the
   current format.
3. Kernels: the FA4 path stops on Hopper (it needs 128-key blocks and uses 80
   and 64 there) and the long-row kernel is Blackwell-only. Use FA4's byte mask
   or Flex, and TileLang for long rows. Check cuDNN Gated DeltaNet (fallback:
   FLA) and QuACK's GEMMs, which need their own tuning file.
4. Treat the full and the pruned pass above the gate as separate packs with a
   shared boundary, so their activations need not coexist.

## Precision

All H100 runs use BF16, with no FP4 simulation (user, 2026-12-25): it would only
slow the experiments down. FP4 experts and projections belong to the final
release model, trained on Blackwell. Fit its thresholds there, since FP4
projections shift the scores.

## Stages

| Stage | Runs | Go on if | Estimate |
| --- | --- | --- | --- |
| 0. Code | Gate, block selection, two-stage loop on the tiny checkpoint, CPU only | Pruning nothing with a zero gate reproduces the ungated model; split and single-process gradients agree | no GPU cost |
| 1. Port | Kernel checks, ten updates, then one ungated BF16 epoch | Losses in the recorded band; ID within 0.02 of `fast-lr5e-5` (0.9098) | $60–100 |
| 2. Screen | About 8 one-epoch gated runs | Best run at 25% kept is within 0.02 ID of its own full-context score and beats random blocks | $200–250 (was $110–180) |
| 3. Confirm | No new training: the selected screen run, scored once on OOD at the chosen setting and at full context | Mean-OOD loss from pruning is at most 0.01, with no single source collapsing (paired bootstrap, per source) | evaluation only |
| 4. Release model | Out of scope here: the chosen setting with FP4 on Blackwell | User decision after stage 3 | open |

- **Time:** an ungated epoch is estimated at 1.3–1.8 h on `gpu_2x_h100_sxm5`
  ($9.58/h on 2026-12-25). The pruned pass adds about 12% more tokens on our
  length mix and the paper measured 1.3× per step, so a gated epoch should take
  1.5–2.3 h ($14–22). **Measured in stage 1:** the ungated epoch took 2.05 h
  ($20); after tuning, 1.5 h ($15) is projected. **Measured in stage 2:**
  a gated epoch takes 2.05 h ($20), and scoring ID at 13 keep settings about
  55 min ($9).
- **Screen order,** one factor at a time: start from the released seed-2
  adapter or from scratch; gate learning rate; gate layer 3 or 7; keep-rate
  range; a second epoch. The paper's gate warmup is 1,000 steps and our epoch
  has 245 updates. An epoch with centred scores and everything else as in
  `gated-scaled` (2026-12-26) scored 0.7890 at 25% kept against that run's
  0.8727. Done since (user, 2026-12-26;
  [record](../../experiments/training/tokengate_pilot/README.md)): the seed-1
  repeat scored 0.7954 at 25% kept, so seeds differ by about as much as the
  variants do; training keep rates of 10-50% scored 0.8204, between the two
  seeds; and six short tests found no gain from matching each pruned pass to its
  full pass. No gate passes the bar. Then, without training: the 4-token
  blocks that all later tokens of the full model read most scored 0.849 at 25%
  kept on 1,024 ID rows, against 0.722 for random blocks and 0.885 for full
  context (`read_check.py`), level with the best trained gate. A scorer at layer 3 trained to
  predict those reads then scored 0.795, passing its rule with 57% of the lead
  over random blocks (`predict_check.py`). A wider scorer, one that sees its
  whole segment, and each of them at layer 7 scored 0.794-0.804, no better than
  the simple one, so the gate stays at layer 3. Short tests that start the gate
  from that scorer, trained on or frozen, beat the zero start by 0.10-0.11 in loss
  with agreeing seeds, and reach 0.853 and 0.835 on ID at 26% kept (one seed each;
  `start_tests.py`). Approved 2026-12-27: one full epoch from the scorer and the
  ungated epoch's adapter, at training keep rates of 1-50% (`informed.json`).
  It is the best gated run at every rate, 0.930 at 51% kept and 0.889 at 26%, but
  its full context rose to 0.940, so it loses 0.052 at 26% and misses the bar.
  On OOD (user's request, not used for tuning) neither holds: 0.882 at full context
  against the candidate's 0.899, 0.848 at 51% kept and 0.781 at 27%.
  Longer term the user prefers a simpler recipe that works from a fresh start: fit
  the scorer on the unadapted model's reads, then train one gated epoch with a fresh
  adapter from it. Untested: whether that model's reads are as good a guide.
  Short gate-only tests proved too noisy to choose a schedule or an
  optimizer.
- **Fixed:** Gleipnir 1 data, Kimi soft targets, batch 32, adapter shape,
  AdamW at 5e-5 for the LoRA.
- **Evaluation:** the 3,012-row CoT-removed ID set, scored in the training
  stack at full context and over the keep-rate and threshold sweep above.
  Report macro and per-source pAUROC@20, recall at 1% FPR, calibration and
  ties. Tune on ID only; OOD is one check afterwards
  that nothing broke (user, 2026-12-25).
- **Baselines at equal tokens kept:** random blocks, most recent blocks, head plus tail,
  and the training-free selection of the
  [token-slack diagnostic](../../experiments/serving/qwen4_token_slack/README.md).
- **Noise:** no repeated seeds for now (user, 2026-12-25); the spread across
  the screen's runs serves as the variance estimate. It mixes setting effects
  with seed noise, so read it as a rough upper bound. For reference, three
  NVFP4 seeds spanned 0.013 ID: treat smaller gaps between runs as ties.
  Pruned against full context within one run is a paired comparison and
  should be less noisy.

## If this is reopened

The user considers this fundamental research, out of scope for the project for
now (2026-12-27). Their reading of the OOD result: one soft score per transcript
carries too little signal for the gate to learn a choice that generalizes, and it
may need a teacher that gives well-calibrated scores for which tokens to prune.
Nothing below has been tested.

- **Teacher.** The user's idea is a stronger LLM that marks which parts of a
  transcript matter. Its evidence may differ from what the monitor uses, and its
  scores would need a calibration check. An alternative is to measure each block's
  effect on the monitor's score by hiding random sets of blocks; that costs many
  passes per transcript and undervalues repeated evidence.
- **Gate pretraining** (user's idea, 2026-12-27). Train only the gate, with
  the model frozen, on a few billion tokens of relevant unlabelled text by
  next-token prediction, then tune the whole model on the task. This gives a
  loss at every predicted token and far more varied text than the training set.
  To match monitoring, prune the earlier context and predict a later window that
  is never pruned. The window should sit far from the context, or the recent
  blocks should always be kept, or the gate learns mostly to keep the latest
  blocks; the block check found the reads of all later tokens a good guide, but the
  decision token's own reads weak. In the final step, freeze the gate or give it a
  very low learning rate, so that the task loss cannot pull it back toward the
  training set; the frozen-scorer short tests point that way. Keep the text clear
  of the OOD sources' tasks and generators. Rough cost, unmeasured: 20-40 H100
  hours for two billion tokens. Cheap first test: train the gate on about 100M
  tokens and score the ungated adapter, unchanged, on ID at 25% kept, against the
  scorer that predicts reads (0.795), random blocks (0.722) and the real reads
  (0.849). Scale up only if it clearly beats 0.795 and holds on OOD.
- **Why it could help OOD.** Neither teacher needs labels, so the scorer could
  learn from a wider range of transcripts than the training set, separately from
  the monitor's adapter. Calibrated scores would also allow pruning by threshold
  instead of a fixed share.
- **First test.** Prune with the teacher's own scores before training a scorer. If
  that cannot stay within 0.02 of full context at 25% kept, a scorer trained to
  copy it is unlikely to. The full model's reads, the one dense target tried so far,
  miss this: 0.849 against 0.885 on 1,024 ID rows.
- **Limit.** Better block scores would not by themselves fix the 0.018 OOD loss at
  full context. Scoring the one-epoch gate on OOD (about $18) would show whether the
  second epoch caused it.

## Open decisions

1. **Evasion.** A gate gives an attacker a new target: make the harmful step
   look skippable. Stage 3 should at least check which blocks are kept on
   caught and missed positives.

# TokenGate pilot for Gleipnir 2 35B on two H100s

Status: planned; nothing implemented or launched. User direction, 2026-12-25:
prototype on Lambda H100s, then train the chosen variant with FP4 projections
on Blackwell. Thresholds, arms and costs below are proposals to freeze in the
experiment README before the first run.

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
4. BF16 experts: the NVFP4 GEMMs are Blackwell-only.
5. Treat the full and the pruned pass above the gate as separate packs with a
   shared boundary, so their activations need not coexist.

## Simulating FP4 on the H100s

This works for numerics, not for speed. Every NVFP4 value before its tensor
scale is exact in BF16 (checked over all 1,016 products of an E2M1 magnitude
and an E4M3 scale). So quantize as serving does, decode to BF16, multiply, and
apply the tensor scale afterwards. What differs is rounding inside the GEMM.

- **Experts:** keep the two packed NVFP4 copies and decode one layer at a time;
  two decoded BF16 copies would not fit.
- **Projections:** quantize the merged weight (base plus LoRA) and the
  activations as the deployed export does, with straight-through gradients.
- **Check first:** the quantizer's Triton kernels on Hopper, then one pack
  against the real NVFP4 path on a B300.

The final variant still trains and is evaluated on Blackwell.

## Stages

| Stage | Runs | Go on if | Estimate |
| --- | --- | --- | --- |
| 0. Code | Gate, block selection, two-stage loop on the tiny checkpoint, CPU only | Pruning nothing with a zero gate reproduces the ungated model; split and single-process gradients agree | no GPU cost |
| 1. Port | Kernel checks, ten updates, then one ungated BF16 epoch | Losses in the recorded band; ID within 0.02 of `fast-lr5e-5` (0.9098) | $60–100 |
| 2. Screen | About 8 one-epoch gated runs | Best run at 25% kept is within 0.02 ID of its own full-context score and beats random blocks | $110–180 |
| 3. Confirm | No new training: the selected screen run, scored once on OOD | Its ID loss at the chosen K, against its own full-context score, is at most 0.01 (paired bootstrap reported); OOD reported per source | evaluation only |
| 4. FP4 | Simulated FP4 arm, then the Blackwell run | Set after stage 3 | open |

- **Time:** an ungated epoch is estimated at 1.3–1.8 h on `gpu_2x_h100_sxm5`
  ($9.58/h on 2026-12-25). The pruned pass adds about 12% more tokens on our
  length mix and the paper measured 1.3× per step, so a gated epoch should take
  1.5–2.3 h ($14–22). Stage 1 replaces these guesses with measurements.
- **Screen order,** one factor at a time: start from the released seed-2
  adapter or from scratch; gate learning rate; gate layer 3 or 7; budget range;
  a second epoch. The paper's gate warmup is 1,000 steps and our epoch has 245
  updates, so too few updates is the first suspect if the gate learns nothing.
- **Fixed:** Gleipnir 1 data, Kimi soft targets, batch 32, adapter shape,
  AdamW at 5e-5 for the LoRA.
- **Evaluation:** the 3,012-row CoT-removed ID set, scored in the training
  stack at full context and at 50%, 25% and 12.5% kept, and K = 2,048 and 1,024.
  Report macro and per-source pAUROC@20, recall at 1% FPR, calibration and
  ties. OOD plays no part in choosing.
- **Baselines at equal K:** random blocks, most recent blocks, head plus tail,
  and the training-free selection of the
  [token-slack diagnostic](../../experiments/serving/qwen4_token_slack/README.md).
- **Noise:** no repeated seeds for now (user, 2026-12-25); the spread across
  the screen's runs serves as the variance estimate. It mixes setting effects
  with seed noise, so read it as a rough upper bound. For reference, three
  NVFP4 seeds spanned 0.013 ID: treat smaller gaps between runs as ties.
  Pruned against full context within one run is a paired comparison and
  should be less noisy.

## Open decisions

1. **Prefix caching.** The adopted serving stack reuses the cache as a
   trajectory grows. A top K over the whole trajectory can change its choice
   every turn, which invalidates the cache above the gate. Choosing within
   fixed segments, with a fixed score scale, would keep it reusable. Decide
   before stage 2, because it changes what is trained.
2. **Evasion.** A gate gives an attacker a new target: make the harmful step
   look skippable. Stage 3 should at least check which blocks are kept on
   caught and missed positives.

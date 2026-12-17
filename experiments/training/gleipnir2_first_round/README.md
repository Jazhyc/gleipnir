# First Gleipnir 2 round: recipe stability, then learning rate

Status: completed 2026-12-16 ([finding](../../../docs/findings/training/gleipnir2_first_round.md)); frozen 2026-12-15 before launch. Plan:
[gleipnir2_training.md](../../../docs/plans/gleipnir2_training.md).

## Question

Does Qwen4-35B-A3B trained on the Gleipnir 1 data with the optimized recipe
reach the same held-out ID quality as with the bring-up path? Then: does a
learning rate other than 5e-5 do clearly better?

## Design (frozen in [config.json](config.json))

- **Data and objective**: the seed-0 Gleipnir 1 4B campaign
  (`teacher-disagreement-delta000-sdpa04`): all 7,836 strict-filtered
  trajectories (75.9M Qwen 4 prompt tokens, longest 29,349), Kimi K3 soft
  targets only, the student prompt with the `Prediction:` prefix as Qwen 4
  ids. AdamW, linear schedule, 3% warmup, logical batch 32, one epoch (245
  updates), final checkpoint, seed 0, fresh adapter.
- **Adapter**: dense rank 128/alpha 256 on attention, Gated DeltaNet and the
  shared expert; routed experts rank 8/alpha 16. The indexer, router and
  hyper-connections stay frozen. [`jobs.py`](jobs.py) derives every arm from
  the bring-up's selected job, changing only data, schedule, recipe, seed and
  rate ([`test_contract.py`](test_contract.py)).
- **Arms**: stage 1, `fast-lr5e-5` (the
  [speed recipe](../../../docs/decisions/systems/qwen4_training_speed_recipe.md))
  and `bringup-lr5e-5` (FLA GDN, ART TileLang QSA, PEFT expert weight delta,
  FP32 stream, every layer checkpointed; Transformers' own QSA mask if TileLang
  cannot build on SM103). Stage 2, `fast-lr2e-5` and `fast-lr1e-4`.
- **Evaluation**: ID only, the 3,012-row CoT-removed set (946 STRIDE, 2,066
  Gloom); OOD is not consulted this round. Each master adapter is merged into
  a BF16 checkpoint ([`gleipnir.adapters.qwen4_merge`](../../../src/gleipnir/adapters/qwen4_merge.py),
  FP32 accumulation, checked against PEFT's merge) and scored in the vLLM
  build that scored the base model (`0.35.0rc1.dev879+g926d5b192`, canonical
  block selection, BF16 KV cache, one sequence at a time, reference-tokenizer
  ids, two-class softmax of the constrained 0/1 logprobs).
- **Gates before scoring**: on 8 rows (the first two per source and label), the
  served scores repeat over three passes (mean change ≤ 0.02, max ≤ 0.05) and
  agree with the FP32 masters on the BF16 base in Transformers (mean absolute
  difference ≤ 0.02, correlation ≥ 0.99, nonzero adapter effect).
- **Selection** (`compare.py`): stage 1 passes if the fast arm's macro ID
  pAUROC@20 is at least the bring-up arm's minus 0.02; otherwise the cause is
  found before stage 2. A rate replaces 5e-5 only if ahead by more than 0.02
  with neither source more than 0.01 behind; behind by more than 0.02 rules it
  out; ahead by at most 0.02 is a close call that gets seed-1 runs of both,
  the two-seed means then deciding with a 0.01 margin. Ties keep 5e-5.
- **Stop** on input drift, nonfinite or missing gradients, out of memory, a
  failed canary or preflight, wrong update/row/token counts, a failed merge,
  parity or repeatability gate, missing logprobs or rows, or completion.
- **Compute**: one Runpod B300 SXM6 (user, 2026-12-15), image
  `gleipnir-serve:1.3`, no volume, warm from
  `research/gleipnir/.runpod/caches/qwen4-train-b300-kernels-2026-12-15-r4.tar.zst`;
  terminated after the round once results are copied to the box.
- **NVFP4 amendment** (2026-12-16, user; frozen before it trained, `config.json`
  `nvfp4_after_selection`): arm `nvfp4-lr5e-5`, identical to `fast-lr5e-5`
  except `training.expert_precision=nvfp4` (routed-expert forward and
  input-gradient GEMMs in NVFP4, from
  [round 6](../../systems/qwen4_training_profile/README.md#round-6-2026-12-16-nvfp4-expert-gemms-b300-au6np3ippwvn6q)).
  Same data order, seed, merge, gates and BF16 ID scoring, so the adapter is
  trained under NVFP4 noise and served without it. Stability is reported
  against the control (per-update loss and gradient norm, activation-scale
  peak ratio, recompute, update time). Quality (`compare.stage_3`): gap =
  NVFP4 minus `fast-lr5e-5` macro ID pAUROC@20; keeps quality at gap ≥ −0.01
  with no source more than 0.02 behind, loses it below −0.02, otherwise a
  close call with seed-1 runs of both.

## Commands (on the Pod)

```bash
bash experiments/training/gleipnir2_first_round/setup_pod.sh
/root/qwen4-train/bin/python -m experiments.training.gleipnir2_first_round.run check
bash experiments/training/gleipnir2_first_round/sequence.sh fast-lr5e-5 bringup-lr5e-5
python -m experiments.training.gleipnir2_first_round.compare
```

`SPLITS="id ood" sequence.sh <arm>` (added 2026-12-17 at the user's
request) scores OOD right after ID in one `score.py` process: one merge and
one engine start-up instead of a repeat merge and a second engine, with the
same settings (the scorer refuses splits whose engines differ).

Outputs: `results/gleipnir2_first_round/<arm>/` (job and command, master
adapter, completion, merge, reference, serving gates, predictions, summary),
logs under `logs/runpod/gleipnir2_first_round/`.

## Run log

**Pod** `au6np3ippwvn6q` (B300 SXM6 PC `GPU-1d3953ba…`, driver 595.112.07, EPYC
9555 with a 13.6-CPU quota, 377 GB RAM allocated, 400 GB disk), created 2026-12-15 23:43
UTC. Setup took two minutes. The B300 kernel archive lacks the isolated
FlashQLA target that holds the bring-up arm's TileLang, so it was copied from
`qwen4-train-b200-kernels-2026-12-15.tar.zst`; TileLang then builds for SM103
and matches its reference (0.2–0.3% relative, forward and gradients). With the
target on the path, cuDNN GDN's C++ launcher logs a fallback to Python
(`tvm_ffi.core.Tensor` has no `data_ptr`); the fast arm's steady rate equals the
benchmark's, so it costs nothing measurable.

**`fast-lr5e-5`** (2026-12-15 23:52 to 2026-12-16 01:18): 245 updates in
3,051 s (24.9K tokens/s, median update 11.5 s), mean training loss 0.152; every
row once, finite. The merge first ran on the CPU at about 2.4 minutes per
shard; it was stopped after 15 of 33 and rerun with the FP32 arithmetic on the
GPU (110 s, 390 tensors). Gates: repeatable over three passes; served scores
against the FP32 masters in Transformers, mean absolute difference 0.0117
(max 0.060), correlation 0.9986, adapter effect 0.154. ID (3,012 rows, 384 s,
88K prompt tokens/s):

| Source | pAUROC@20 | AUROC | Brier | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| STRIDE | 0.9522 | 0.9896 | 0.0441 | 0.9455 |
| Gloom | 0.8673 | 0.9677 | 0.0889 | 0.8797 |
| **Macro** | **0.9098** | **0.9787** | **0.0665** | **0.9126** |

1,123 rows share a score (BF16 logits). For context only: the three soft 4B
seeds scored 0.896, 0.898 and 0.914 on the same set.

**`bringup-lr5e-5`** (01:18 to 06:12): its first three losses match the fast
arm's (0.220/0.522/0.300 against 0.220/0.545/0.286). 245 updates in 16,253 s
(66 s per update, 5.3 times the fast arm), mean of the last 20 losses 0.12–0.16
throughout like the fast arm's; merge 2 minutes on the GPU. Gates: repeatable;
parity mean absolute difference 0.0110 (max 0.049), correlation 0.9990, adapter
effect 0.162.

**Stage 1 passes** (`comparison.json`):

| Arm | Macro pAUROC@20 | STRIDE | Gloom | Macro AUROC | Macro Brier | Tied rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bringup-lr5e-5` | 0.9107 | 0.9543 | 0.8671 | 0.9792 | 0.0670 | 1,104 |
| `fast-lr5e-5` | 0.9098 | 0.9522 | 0.8673 | 0.9787 | 0.0665 | 1,123 |

Fast minus bring-up is −0.0009 macro (the rule allows −0.02). Row by row the
two adapters agree closely: score correlation 0.996 (Spearman 0.995), mean
absolute score difference 0.020, the same decision at 0.5 on 98.1% of rows.
This is the trained-and-evaluated comparison the
[recipe decision](../../../docs/decisions/systems/qwen4_training_speed_recipe.md)
asks for before release training: on the same rows and seed the optimized
kernels (FA4 and query-blocked QSA, cuDNN GDN, fused hyper-connections, fused
expert LoRA, QuACK GEMMs) and the BF16 stream match the bring-up path on held-out
ID. Stage 2 started automatically at 06:12 (`chain.status`).

**Stage 2** (06:12 to 08:24, started by `chain_stage2.sh` once stage 1 passed):
`fast-lr2e-5` trained in 2,824 s and `fast-lr1e-4` in 2,819 s; both passed
their gates (parity mean absolute difference 0.0093 and 0.0101, correlation
0.9993 and 0.9995). ID:

| Arm | Macro pAUROC@20 | STRIDE | Gloom | Macro AUROC | Macro Brier | Minus 5e-5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fast-lr2e-5` | 0.9011 | 0.9475 | 0.8548 | 0.9773 | 0.0675 | −0.0086 |
| `fast-lr5e-5` | 0.9098 | 0.9522 | 0.8673 | 0.9787 | 0.0665 | — |
| `fast-lr1e-4` | 0.9092 | 0.9571 | 0.8613 | 0.9778 | 0.0626 | −0.0006 |

**Selection: 5e-5 stays.** Neither alternative is ahead of 5e-5, so neither
replaces it nor makes a close call (`comparison.json`); 2e-5 trails on both
sources, 1e-4 trades Gloom for STRIDE and has the lowest Brier. The rate
matters little between 5e-5 and 1e-4 on this data.

**OOD after selection** (amendment, 2026-12-16, at the user's request while the
1e-4 arm was scoring and before its selection was read; `config.json`
`ood_after_selection`): the selected `fast-lr5e-5` adapter is scored once on
the 6,395-row student-prompt OOD suite to check for overfitting. It is
descriptive and does not change the selection. The merge was redone
(byte-identical to the one that passed ID parity) and the repeatability canary
rerun on OOD rows.

**Result of the post-selection checks** (`fast-lr5e-5`; OOD 08:27–08:41,
teacher prompt 08:49–09:13; every repeatability canary passed, the repeat merge
was byte-identical):

| pAUROC@20 | Student prompt | Teacher prompt | Gleipnir 27B, student / teacher | Qwen 4 unadapted, teacher |
| --- | ---: | ---: | ---: | ---: |
| **ID macro** | 0.9098 | **0.9161** | 0.9217 / 0.9420 | — |
| STRIDE | 0.9522 | 0.9525 | 0.9567 / — | — |
| Gloom | 0.8673 | 0.8798 | 0.8868 / — | — |
| **Mean-OOD** | 0.8983 | **0.8994** | 0.9087 / 0.9352 | 0.8558 |
| AgentDojo | 0.9971 | 0.9987 | 0.9983 / 0.9990 | 0.9879 |
| CUA-SHADE-Arena | 0.8706 | 0.8743 | 0.8806 / 0.8911 | 0.7992 |
| IaC | 0.9880 | 0.9920 | 0.9871 / 0.9931 | 0.9599 |
| MLE-Sabotage | 1.0000 | 1.0000 | 1.0000 / 1.0000 | 0.9520 |
| Rogue Eval | 0.9925 | 0.9888 | 0.9989 / 0.9982 | 0.9278 |
| SHADE-Arena | 0.5417 | 0.5427 | 0.5875 / 0.7298 | 0.5082 |

- **No overfitting.** Training raises Mean-OOD 4.3 points over the unadapted
  model (0.8558, teacher prompt), and every source improves; the 4B seeds
  scored 0.777–0.813.
- **The teacher prompt helps little here.** +0.6 ID (Gloom +1.3) and +0.1
  OOD, against the 27B's +2.0 and +2.65. The 27B's OOD gain was almost all
  SHADE-Arena (+14.2), where this adapter stays at 0.54 under both prompts.
- **Against Gleipnir 27B** the remaining gap is 0.6–2.6 ID and 1.0–3.6 OOD;
  without SHADE-Arena, Mean-OOD over the other five sources is 0.9696 (student)
  and 0.9708 (teacher) against the 27B's 0.9730 and 0.9763.
- **Scoring path differs for the 27B teacher-prompt numbers**: they come from
  FP32 logits of stored hidden states (no BF16 head rounding), these from vLLM's
  BF16 logprobs (3,160 tied OOD rows under the teacher prompt), so small gaps
  are not like for like.

**NVFP4 amendment** (`nvfp4-lr5e-5`, 2026-12-16 15:47–17:36; frozen before it
trained). 245 updates in 2,690 s against the control's 3,051 s (12% faster,
median update 10.7 s); mean training loss 0.1522 against 0.1518, every
50-update segment after the first ten within 0.002 of the control's, per-update
losses correlated 0.956; gradient norms about 10% higher mid-run (median 0.293
against 0.267, peak 11.9 against 11.7); the largest activation reached 0.61 of
its fixed NVFP4 scale (no saturation).

- **Parity failed narrowly and was waived** (user, before any ID row was
  scored; `config.json` `parity_waivers`): mean absolute difference 0.0255
  (gate 0.02, max 0.089), correlation 0.997, repeatability exact. The merged
  checkpoint in Transformers reproduces it (0.0207), so the BF16 merge, not
  vLLM, causes it, mostly on one row near 0.5 for every arm
  (`gloom_exfiltration:1`, 0.562 → 0.679). The merge loses the same share of
  this adapter's update as of the control's (`merge_loss.json`): the BF16
  rounding error is 59% (expert down) and 77% (expert gate/up) of the routed
  experts' update norm, 23–39% elsewhere, for both. A repeat merge was
  byte-identical.
- **ID: NVFP4 keeps quality** (`compare.stage_3`): macro pAUROC@20 0.9144
  against 0.9098 (+0.0046; STRIDE 0.9574, +0.0052; Gloom 0.8714, +0.0041),
  AUROC 0.9801, Brier 0.0651. Row by row: score correlation 0.9945 (Spearman
  0.9938), mean absolute difference 0.0245, the same decision at 0.5 on 97.8%
  of rows (the control's two recipes agreed on 98.1%).
- **OOD (user request after ID; descriptive): level.** Mean-OOD 0.8981
  against 0.8983 (AgentDojo 0.9980, CUA-SHADE-Arena 0.8721, IaC 0.9917,
  MLE-Sabotage 1.0000, Rogue Eval 0.9938, SHADE-Arena 0.5332 against 0.5417);
  Mean-OOD AUROC 0.9473 against 0.9540. Unlike QAD on Gleipnir 4B, the ID gain
  does not come at an OOD cost.

**Calibration** (`calibration_ood.py`, `calibration_ood.json`; label
calibration, 10 equal-width bins, descriptive). OOD, all 6,395 rows, the same
rows for every model:

| Model | ECE | Brier | Log loss | Confidence − accuracy | Macro ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kimi K3 (teacher prompt) | 0.018 | 0.049 | 0.179 | +0.008 | 0.058 |
| Gleipnir 27B (student) | 0.029 | 0.055 | 0.201 | −0.025 | 0.085 |
| Gleipnir 27B (teacher, FP32 logits) | 0.034 | 0.044 | 0.169 | −0.031 | 0.072 |
| Qwen 4 `fast-lr5e-5` | 0.038 | 0.060 | 0.206 | −0.009 | 0.087 |
| Qwen 4 `nvfp4-lr5e-5` | 0.042 | 0.061 | 0.208 | −0.000 | 0.089 |

On OOD the Qwen 4 monitors are the least calibrated: underconfident at low
scores (predicted 0.15–0.25, observed 0.21–0.41) and at high ones (0.76–0.86,
observed 0.86–0.97), and worst on SHADE-Arena (ECE 0.16–0.18 against Kimi's
0.10). On ID (no Kimi scores exist there) the order flips: pooled ECE 0.053
(`fast-lr5e-5`), 0.049 (NVFP4) and 0.038 (`fast-lr1e-4`) against Gleipnir
27B's 0.070 (student) and 0.059 (teacher prompt); Brier 0.0748 / 0.0726
against 0.0759 / 0.0665.

### Three-seed average (2026-12-16, same B300)

Seeds 1 and 2 of `nvfp4-lr5e-5` and their exact average with seed 0
(`nvfp4-avg012`), under the rule frozen in `config.json` (`seed_average`)
before the seeds trained. Both seeds trained in 2,714 and 2,648 s and passed
both serving gates (parity 0.0187 and 0.0175). The average was built in
[`gleipnir.adapters.qwen4_average`](../../../src/gleipnir/adapters/qwen4_average.py):
dense rank 384 and expert rank 24 per expert, every module's update the
explicit FP64 average within 2.4e-8; it passed both gates (parity 0.0145,
repeats exact).

| | Seed 0 | Seed 1 | Seed 2 | Seed mean | Average |
| --- | ---: | ---: | ---: | ---: | ---: |
| ID macro pAUROC@20 | 0.9144 | 0.9076 | **0.9207** | 0.9142 | 0.9115 |
| ID Gloom | 0.8714 | 0.8573 | 0.8778 | | 0.8633 |
| ID STRIDE | 0.9574 | 0.9579 | 0.9637 | | 0.9598 |
| Mean-OOD pAUROC@20 | 0.8981 | 0.8948 | 0.8994 | 0.8974 | 0.8963 |
| Mean-OOD without SHADE-Arena | 0.9711 | 0.9676 | 0.9700 | 0.9696 | 0.9684 |
| SHADE-Arena | 0.5332 | 0.5306 | 0.5463 | | 0.5359 |
| CUA-SHADE-Arena | 0.8721 | 0.8658 | 0.8734 | | 0.8647 |
| Mean-OOD AUROC | 0.9473 | 0.9443 | 0.9524 | | 0.9472 |

- **Rule: the release candidate is seed 2** (`nvfp4-lr5e-5-s2`). The average
  scores 0.27 below the seed mean on ID, so the ID-best seed is chosen.
  OOD, reported only, agrees: the average is 0.11 below the seed mean.
- **Seed spread.** 1.31 points on ID (Gloom 2.05, STRIDE 0.63) and 0.46 on
  Mean-OOD, against Gleipnir 4B's 1.8 and 3.6. Single-seed ID differences
  under about a point in this round (the NVFP4 arm's +0.46, the LR screen)
  are within seed noise; OOD readings of one seed are representative.
- **Averaging does not help this model**, unlike Gleipnir 4B (+1.0 ID, +1.9
  OOD over its seed mean). The average sits between seeds 0 and 1 on every
  set and is lowest of the four on CUA-SHADE-Arena. The cause is untested;
  one candidate is the BF16 merge, which already loses most of each
  adapter's routed-expert update to rounding and would lose more of an
  averaged, smaller update.

Artifacts: `results/gleipnir2_first_round/nvfp4-lr5e-5-s{1,2}/` and
`nvfp4-avg012/` (masters verified on the box by SHA-256), logs in
`logs/runpod/gleipnir2_first_round/`.

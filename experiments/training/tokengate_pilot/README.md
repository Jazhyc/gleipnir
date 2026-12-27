# TokenGate pilot

Learned token pruning for Gleipnir 2 35B. The hypothesis, stages, baselines,
selection rules and costs are in the [plan](../../../docs/plans/tokengate_pilot.md);
this file records what was built and run.

## Stage 0: code, CPU only (2026-12-25)

| Part | Where |
| --- | --- |
| Spans, per-segment selection (keep rate or threshold), scorer, attention gains, reference gated attention | `src/gleipnir/training/token_gate.py` |
| Gated Qwen 4 forward: shared prefix, full and pruned branches, stage split | `src/gleipnir/training/backends/qwen4_token_gate.py` |
| One update on one or two processes: packs, both losses, global gradient norm, AdamW groups, one saved adapter | `src/gleipnir/training/gated_pipeline.py` |

Both go-on criteria hold on the random 8-layer test model (sparse attention at
layers 3 and 7, gate at 3, split after layer 4), with per-segment reference
kernels:

- A zero gate that prunes nothing gives the ungated logits (FP32, tolerance
  1e-6 absolute, 1e-5 relative), at full context and at a keep rate of 1.
- Two Gloo processes give the single-process gradients (1e-7, 1e-4), then the
  same metrics, adapter and gate after two clipped AdamW steps: gated with one
  or two units in flight, ungated, and gated in BF16.

The tests also check that packed rows prune as they would alone, that finished
segments keep their blocks when a trajectory grows, that the pipeline's
gradients equal those of one joint graph (with and without checkpointing), and
that every gate parameter gets a gradient.

```bash
pytest tests/training/test_token_gate.py tests/training/test_qwen4_token_gate.py
pytest tests/integration/test_gated_pipeline.py
```

This says nothing about quality, speed or memory: the test model is random.

### Choices that differ from the paper

- **Score scale:** scores are centred and divided by their spread, both running
  values over training updates that are frozen afterwards, then bounded at ±8.
  The paper divides by the RMS over the input and does not centre. Ours keeps
  later text from changing earlier choices. The first gated run used only the
  bound, the second an uncentred running RMS, the third this one, which did
  worse than the second ([results](#gated-epochs)).
- **Score unit:** the mean over each 4-token block. Blocks that are only partly
  trajectory are protected.
- **Temperature:** `log m / log p`, with both counts capped at the indexer's
  2,048-token budget, since a sparse layer never reads more keys.
- **Minimum kept:** the 512-token floor applies to the first segment. A floor
  on the whole row would change earlier choices as the row grows.
- **Optimizer:** AdamW for the gate too; the paper uses Muon for its matrices.
- **Matching the full pass (option, no gain in [short tests](#matching-the-full-pass-no-gain-2026-12-26)):** we
  supervise one token per row, the paper every answer token. `match_weight`
  adds the distance between a row's pruned and full final states (2,048
  values at the prediction token), each dimension divided by its variance over
  training rows: 0 is a perfect match, about 2 another row's state. The full
  pass is a fixed target. Weight 0 is the training used so far. The log's
  `pull_task` and `pull_match` are the two losses' gradient norms at that state,
  for choosing the weight. In `gate_tests.py`, `match`, `seed` and `adapter_lr`
  set the weight, the row order and keep rates, and whether the adapter trains.

## Stage 1: the H100 port

One ungated BF16 epoch on two Lambda H100s, split by layer, against the first
round's B300 arm `fast-lr5e-5` (seed 0). Contract, changes from that arm, gates
and stop conditions: [`config.json`](config.json), frozen before launch. No
gated screen, OOD run, repeated seed or FP4 belongs to this stage.

| File | Role |
| --- | --- |
| `data.py` | the arm's rows and order; refuses any pack that differs from its 4,143 recorded packs |
| `run.py` | `train`, `score` (ID set, in the training stack) and `smoke` (gated memory and time only) |
| `kernels.py` | Hopper attention and GDN kernels against FP32 references, with timings |
| `tune.py`, `tuned.json` | speed variants at learning rate zero; the settings they selected |
| `compare.py` | applies the frozen gates to the results |
| `gate_tests.py` | short gate-only tests on a frozen adapter |
| `setup_host.sh`, `env.sh` | host setup and environment |

The gated kernel (`src/gleipnir/kernels/gated_qsa.py`) is the TileLang kernel
with each logit started at the key bias instead of zero. A first version kept
that kernel unchanged and carried the bias in 32 extra head channels
(`gate_channels`); a head width of 288 breaks the kernel's tiling (two-wide
instead of four-wide atomics, addresses modulo 9) and took 2.5x the ungated
time. Only the last-layer trim, which reads a few positions, still uses it.

### Result (2026-12-25): stage 1 passed

Campaign `tokengate-h100`, `gpu_2x_h100_sxm5`, 3.9 h, about $37 with the tuning
below. Artifacts: `results/tokengate_pilot/`, `logs/lambda/tokengate_pilot/`.

| Gate | Result | Limit |
| --- | --- | --- |
| Epoch mean loss against `fast-lr5e-5` | 0.15192 against 0.15179 (+0.0001; per-update correlation 0.983) | 0.005 |
| Packs and tokens | 4,143 and 75,945,659, identical | identical |
| Macro ID pAUROC@20 | **0.9106** (reference 0.9098; score correlation 0.996) | at least 0.8898 |
| Scorer on the reference adapter, 128 rows | mean absolute error 0.012, correlation 0.9985 | 0.03, 0.99 |
| Kernels, relative error | at most 0.73% | 3% |

The epoch took 2 h 3 min (30.0 s per update, 10.3K tokens/s). The gated gain
gradient first failed at 3.6-3.8% (BF16 cancellation); centring the scores on
their maximum brought it to 0.6%.

### Speed after the epoch

`tune.py` times updates 4-6 at learning rate zero; `tuned.json` holds the
settings to use from now on (`run.py --overrides`). The epoch above did not use
them.

| Setting | Tokens/s | Against the epoch's settings |
| --- | --- | --- |
| Epoch's settings | 10,376 | |
| No cap on tokens in flight | 12,591 | +21% |
| ... and QuACK experts and router | 12,871 | +24%, not adopted: not combined with the rest |
| No cap, query-blocked attention (`flex_qblock`), split 19/21, 20/20, 21/19 | 13,124, 13,279, 13,291 | +26% to +28% |
| ... 20/20 with a 32-bit sort of the block keys (`tuned.json`) | **13,821** | **+33%** |

- **Projection:** an ungated epoch at 22.4 s per update, 1.5 h, $15. Not run.
- **Losses:** the cap, the split and the sort change no loss digit. Changing
  the attention or expert kernel moves single-update losses by up to 0.042;
  this epoch and the B300 differ by up to 0.061 on their first updates.
- **Attention, 27.9K tokens, real key selections, forward and backward:**
  TileLang 110 ms, query-blocked 101 ms, gated TileLang 125 ms, gated
  query-blocked 107 ms. The first gated version took 2.1-2.5x TileLang.
- **Memory:** 8.8 GiB free on the first stage over the timed updates, which
  hold up to 54.3K tokens in flight; the epoch's worst pair has 57.4K.

### The hang with several passes in flight: fixed

`max_in_flight: 4` hung before the first update. Loading a GPU kernel for a new
shape waits for all work on that GPU, and an unmatched NCCL transfer keeps the
GPU busy until its peer joins, so both ranks waited on each other. Opening the
channels at start-up did not cure it. `StageLink` now starts a send only after
the receiver reports, over Gloo, that it is ready. Confirmed on GPUs: same
losses and gradient norms on the first two updates, 24-25 s per update against
32.6 s with two passes. CPU tests cannot show this hang.

## Stage 2, first part: gated runs (2026-12-25/26)

Same campaign name, second rental, 9.2 h, about $88 with the short tests. Rows,
order, packs and seed are those of the ungated epoch; settings from
`tuned.json`.

### Gated epochs

245 updates each (about 2 h 4 min), gate and adapter trained together, gate at
AdamW 1e-4, both rates decaying to zero. Macro ID pAUROC@20 on 3,012 rows. The
first 512 tokens are always kept, so more is kept than the nominal rate.

| Kept (nominal) | `gated-epoch`: fixed scale | `gated-scaled`: running RMS | Random blocks, `gated-scaled` |
| --- | --- | --- | --- |
| 100% | 0.9175 | 0.9132 | |
| 51% (50%) | 0.8880 | **0.9147** | not run |
| 26% (25%) | 0.7492 | **0.8727** | 0.7964 |
| 14% (10%) | 0.6270 | **0.8119** | 0.6761 |
| 10% (5%) | 0.5761 | **0.7664** | 0.6395 |
| 8% (2%) | 0.5509 | 0.7007 | not run |

- **Both miss the stage 2 bar** (at 25% kept, within 0.02 of full context and
  better than random). `gated-epoch` is worse than random: its scores stayed
  near ±0.006, so the gate got almost no gradient. `gated-scaled` beats random
  by 0.076 but loses 0.041.
- **Keeping half costs nothing measurable** on ID in `gated-scaled`; random
  blocks were not scored there, so the gate's share of that is unknown.
- **Full context is unharmed:** 0.9132 against 0.9106 ungated.
- **At 25% kept,** Gloom Exfiltration falls from 0.865 to 0.820 and Test Stride
  from 0.961 to 0.926. Rows over 16K tokens lose least (pooled 0.923 to 0.915).
- **Thresholds** matched to the same share score alike (0.875 at 25%).
- One seed each. OOD was not scored.

### Centred epoch: worse (2026-12-26)

`gated-centred` changes only the centring of the scores against
`gated-scaled`. Third rental, 3.8 h, about $36, of which $4 went to a first
host whose GPU fabric never initialized (CUDA error 802).

| Kept (nominal) | Gate | Random blocks | `gated-scaled` gate | `gated-scaled` random |
| --- | --- | --- | --- | --- |
| 100% | 0.9246 | | 0.9132 | |
| 51% (50%) | 0.8911 | 0.8869 | 0.9147 | not run |
| 26% (25%) | 0.7890 | 0.7541 | 0.8727 | 0.7964 |
| 14% (10%) | 0.6750 | 0.6580 | 0.8119 | 0.6761 |
| 10% (5%) | 0.5882 | 0.5853 | 0.7664 | 0.6395 |
| 8% (2%) | 0.5484 | not run | 0.7007 | not run |

- **Misses the bar:** 0.136 below full context at 25% kept, and only 0.035
  above random blocks. At 50% it is level with them.
- **Training:** the pruned loss led `gated-scaled` until update 60 (0.295
  against 0.363), then stalled: 0.259 against 0.178 over updates 221-240.
- **Cause unknown.** The median gradient norm stayed at 15-19 from update 71,
  against 5-12 for `gated-scaled`. A smaller divisor does not explain it: the
  two were equal (0.0018-0.0020) over the last 70 updates. Nor does the clip
  the gate shares with the adapter: it acted on every update of both runs, and
  the adapter's full-context loss was the same (0.140 against 0.136).
- **Not a save or load fault:** the stored offset and spread equal the last
  training values.
- **Within run-to-run variation:** see the repeat below. The short test that
  favoured centring did not predict this epoch either.

### Repeat with seed 1: the gate varies by 0.08 (2026-12-26)

`gated-scaled-s1` repeats `gated-scaled` with another seed (row order, initial
adapter, keep rates; `repeat_seed1.json`).

| Kept (nominal) | Seed 1 gate | Seed 1 random | Seed 0 gate | Seed 0 random |
| --- | --- | --- | --- | --- |
| 100% | 0.9114 | | 0.9132 | |
| 51% (50%) | 0.8902 | 0.8723 | 0.9147 | not run |
| 26% (25%) | 0.7954 | 0.7501 | 0.8727 | 0.7964 |
| 14% (10%) | 0.7155 | 0.6429 | 0.8119 | 0.6761 |
| 10% (5%) | 0.6684 | 0.5796 | 0.7664 | 0.6395 |
| 8% (2%) | 0.6266 | not run | 0.7007 | not run |

- **Misses the bar:** 0.116 below full context at 25% kept, 0.045 above
  random blocks.
- **The seed moves the 25% score by 0.077** and the full-context score by
  0.002, so the instability is in the pruned pass. Most of it is Gloom
  Exfiltration (0.689 against 0.820). Even random blocks differ by 0.046, so
  the adapter's tolerance of missing text varies too, not only the choice.
- **Centring is undecided:** the centred epoch's 0.7890 is level with this
  repeat. So is the claim that half the tokens can go for free: seed 1 loses
  0.021 there.
- **Training loss hid it.** Pruned loss over updates 161-240 was 0.214, against
  0.193 for seed 0 and 0.259 for the centred run.

### Training keep rates of 10-50%: within the 1-50% seeds (2026-12-26)

`gated-keep10` is `gated-scaled` (seed 0, same rows) with training keep rates
drawn from 10-50% instead of 1-50% (`keep_10_50.json`).

| Kept (nominal) | Gate | Random blocks | 1-50%, seeds 0 and 1 |
| --- | --- | --- | --- |
| 100% | 0.8932 | | 0.9132, 0.9114 |
| 51% (50%) | 0.8757 | 0.8683 | 0.9147, 0.8902 |
| 26% (25%) | 0.8204 | 0.7757 | 0.8727, 0.7954 |
| 14% (10%) | 0.7298 | 0.6831 | 0.8119, 0.7155 |
| 10% (5%) | 0.6408 | 0.6253 | 0.7664, 0.6684 |
| 8% (2%) | 0.5962 | not run | 0.7007, 0.6266 |

- **Misses the bar:** 0.073 below its full context at 25% kept, 0.045 above
  random blocks. The 1-50% seeds bracket it, so one run shows no gain.
- **Full context is the lowest of the gated runs,** 0.017 below the ungated
  epoch and mostly on Gloom Exfiltration (0.826). One run cannot say whether
  the range or chance did that.
- **The training rows did not predict it.** Over updates 221-240 the pruned
  loss was 0.155 against 0.139 at full context, a gap of 0.016 (0.039 in
  `gated-scaled`, which keeps less in training). Each row is seen once, so this
  is not memorized; the loss from pruning is larger on the ID sources.

### Short gate-only tests

`gate_tests.py` freezes the ungated epoch's adapter and trains only the gate on
960 training rows. Every test starts from the same gate and sees the same rows
in the same order. The figure is the soft-target loss (lower is better) on 576
training rows the gate has not seen; the adapter has, so this measures block
choice, not monitor quality. Loss at full context is 0.151-0.166.

| Test (4 rows per step, 240 steps, AdamW 1e-4 unless noted) | Gate, 25% | Random, 25% | Gate, 10% | Random, 10% |
| --- | --- | --- | --- | --- |
| Constant rate, not centred | 0.423 | 0.353 | 0.557 | 0.444 |
| **Constant rate** | **0.286** | 0.362 | **0.376** | 0.468 |
| Fade to zero from the start | 0.318 | 0.363 | 0.464 | 0.447 |
| Constant, fading over the last fifth | 0.391 | 0.381 | 0.485 | 0.456 |
| The same, 16 rows per step, 60 steps | 0.344 | 0.375 | 0.475 | 0.460 |
| Constant, Muon for the gate's matrices | 0.431 | 0.400 | 0.547 | 0.475 |

- **Centring:** the uncentred gate's scores had mean 1.08 and spread 0.35, so
  about 90% of the size they were divided by was an offset all blocks shared.
  Its raw scores grew twelvefold in the second half while it fell behind random
  blocks. The centred gate stayed steady and beat them. A full
  epoch did not confirm this ([above](#centred-epoch-worse-2026-12-26)).
- **The tests cannot rank schedules or optimizers.** The constant and
  late-fade tests are identical for 192 steps, yet at step 120 their gain over
  random blocks differed by 0.08-0.10. GPU rounding differs from the first step
  and the choice of blocks amplifies it. More evaluation rows do not remove
  this; it needs repeated training runs or a steadier setup.
- **Not tested with centring:** 1e-3 for the matrices. It ran uncentred, trailed
  random blocks at step 120 and was stopped at about step 180.

Records: `results/tokengate_pilot/{gated-epoch,gated-scaled,gate-tests,gate-offset,gate-centred,gate-rescore}`.

### Matching the full pass: no gain (2026-12-26)

Six short tests (`match_tests.py`, `results/tokengate_pilot/match-tests`): 960
training rows, 240 steps of 4 rows, gate and adapter trained together from the
ungated epoch's adapter, keep rates 10-50%, no centring. Matching at weight 3,
set by a 40-step calibration. Soft-target loss on 576 other training rows, all
of which the starting adapter had trained on.

| Test | Full | Gate, 25% | Random, 25% | Gate, 10% | Random, 10% |
| --- | --- | --- | --- | --- | --- |
| Plain, seed 1 | 0.165 | 0.237 | 0.274 | 0.324 | 0.412 |
| Plain, seed 2 | 0.161 | 0.350 | 0.244 | 0.503 | 0.362 |
| Plain, seed 3 | 0.167 | 0.232 | 0.248 | 0.336 | 0.360 |
| Matching, seed 1 | 0.172 | 0.293 | 0.235 | 0.433 | 0.379 |
| Matching, seed 2 | 0.185 | 0.318 | 0.312 | 0.463 | 0.470 |
| Matching, seed 3 | 0.159 | 0.198 | 0.246 | 0.291 | 0.407 |

- **Gap to full context at 25% kept:** 0.109 plain (0.065-0.189 over seeds),
  0.097 with matching (0.039-0.133). The difference is far inside the seeds'
  spread, for both the mean and the spread itself.
- **The gate does not reliably beat random blocks:** mean loss at 25% kept is
  0.273 against 0.255 plain, 0.270 against 0.264 with matching.
- **The weight rule was flawed.** It balanced the two losses' pull on the final
  state, not on the parameters. At the second step of seed 1, where both runs
  are identical, matching raised the gradient norm from 7 to 1,329.
- **By source,** most of the loss from pruning is on BashBench or BashArena, but
  which one changes with the seed.

### Finished gates disagree

All gates start identical: matrices copied from layer 3's shared expert, readout
zero. The finished readouts of the four gated epochs have cosine similarity
0.10-0.21 (chance: 0 +/- 0.04), while the matrices of the two 1-50% seeds differ
by 6%. The direction the gate takes is set in training, not by its start; whether
the gates still choose similar blocks was not compared.

## Which blocks does the full model read? They beat random ones (2026-12-26)

The user suspects the zero readout gives the gate no useful starting point.
Before starting it from the blocks the full model reads, `read_check.py` asks
whether those beat random blocks. Nothing is trained.

- **Reads:** the attention weight a block receives in the full pass, averaged
  over heads and the attention layers above layer 3, either from **all** later
  tokens or from the **decision** token alone (ties go to the reads of all).
  They come from the kernels' own backward
  ([`block_reads.py`](../../../src/gleipnir/training/block_reads.py)). The
  model's Gated DeltaNet layers also move information; reads do not see that.
- **Arms:** all, decision and random blocks of 4, 16, 32 and 64 tokens, keeping
  25% and 12.5% of each segment (whole blocks at every size). The gate is fresh,
  so its scores add nothing to attention.
- **Model and rows:** the ungated epoch's adapter, which never trained with
  pruning, on 1,024 ID rows: 256 random ones per source and label.
- **Rule:** an arm passes if at 25% kept its ID macro pAUROC@20 is at least 0.02
  above random blocks of its size, the paired bootstrap interval excludes zero,
  and it beats random blocks of every other size. The best passing arm would
  set the gate's start and block size. If none passes, reads do not start the
  gate; larger random blocks doing better would still be a finding.
- **Precision:** on these rows the seed-1 gate's saved lead over random blocks
  has an interval of about +/-0.04. Eight arms are compared, so a bare pass is
  weak evidence.

```bash
torchrun --standalone --nproc_per_node=2 -m \
  experiments.training.tokengate_pilot.read_check run \
  --output results/tokengate_pilot/read-check --snapshot "$SNAPSHOT" \
  --adapter results/tokengate_pilot/ungated-epoch/adapter \
  --overrides experiments/training/tokengate_pilot/tuned.json
python -m experiments.training.tokengate_pilot.read_check judge \
  --output results/tokengate_pilot/read-check
```

### Result

ID macro pAUROC@20 on the 1,024 rows (`results/tokengate_pilot/read-check`), with
the lead over random blocks of the same size and its 95% interval. Everything
kept: **0.885**.

About 27% kept (25% nominal):

| Block tokens | Most read by all | Most read by the decision | Random |
| --- | --- | --- | --- |
| 4 | 0.849 (+0.127 [+0.078, +0.169]) | 0.767 (+0.045 [-0.010, +0.090]) | 0.722 |
| 16 | 0.817 (+0.090 [+0.058, +0.130]) | 0.766 (+0.039 [+0.000, +0.084]) | 0.727 |
| 32 | 0.793 (+0.105 [+0.062, +0.151]) | 0.765 (+0.078 [+0.039, +0.119]) | 0.687 |
| 64 | 0.779 (+0.077 [+0.043, +0.121]) | 0.753 (+0.051 [+0.002, +0.096]) | 0.702 |

About 17% kept (12.5% nominal):

| Block tokens | Most read by all | Most read by the decision | Random |
| --- | --- | --- | --- |
| 4 | 0.806 (+0.187 [+0.133, +0.232]) | 0.625 (+0.006 [-0.050, +0.052]) | 0.619 |
| 16 | 0.778 (+0.156 [+0.112, +0.206]) | 0.666 (+0.044 [-0.005, +0.089]) | 0.622 |
| 32 | 0.749 (+0.167 [+0.114, +0.210]) | 0.677 (+0.095 [+0.050, +0.145]) | 0.582 |
| 64 | 0.722 (+0.105 [+0.058, +0.153]) | 0.652 (+0.036 [-0.015, +0.081]) | 0.616 |

- **Passed; the best arm is the reads of all tokens on 4-token blocks:** 0.849,
  0.127 above random and 0.036 [0.015, 0.055] below full context, with a model
  that never trained on pruned inputs.
- **It matches the best trained gate.** On the same rows, at the same share kept,
  the trained gates score 0.862 (`gated-scaled`), 0.783 (seed 1), 0.800
  (`gated-keep10`) and 0.783 (`gated-centred`).
- **Larger blocks are worse** for the reads of all tokens (0.849 against 0.817 at
  16 tokens, a gap of 0.032 [0.014, 0.050]) and do not help random blocks.
- **The decision token's own reads are a weak guide,** level with random at 4
  tokens and 12.5% kept: most evidence reaches it through other tokens.
- **Not a method by itself.** The reads need the full pass that pruning is meant
  to save, and they include reads by later text, which a gate at layer 3 cannot
  see. Whether that gate can predict them is untested.
- **Metric correction.** The script first used scikit-learn's rescaled partial
  AUROC, which nearly halves differences; the figures above use the project's
  metric. The rule passes the same arms either way. The length bands in
  `compare.py` had the same flaw and were fixed; no figure in this README used
  them.
- **Host.** The instance's NVLink fabric never came up (CUDA error 802), so NVLink
  was switched off and the stages exchanged tensors through host memory. Full
  context reproduced the saved scores on the small test (correlation 0.999).

## Can layer 3 predict those reads? Partly, enough to start from (2026-12-27)

The user's choice before starting the gate from the reads. `predict_check.py`
keeps the model frozen and trains only copies of the gate's scorer.

- **Data:** layer 3's states and every 4-token block's reads by all later tokens,
  from the ungated epoch's adapter on 768 training rows, with 128 other training
  rows to choose the setting.
- **Training:** three epochs, one pack a step. The loss is the cross-entropy
  between a segment's targets and the softmax of its scores. Six settings: the
  target is each block's `share` of its segment's reads or the `top` 25% of
  blocks, at learning rates 3e-4, 1e-3 and 3e-3. The one whose 25% kept blocks
  capture the most reads on the 128 rows is used.
- **References on those rows:** the real reads (the best possible), random blocks,
  and each block's place in its segment alone, which needs no text.
- **Quality:** the block check's 1,024 ID rows at 25% and 12.5% kept, by
  predicted reads, real reads and random blocks. ID rows choose nothing.
- **Rule:** the reads are predictable enough to start the gate if, at 25% kept, the
  predicted blocks recover at least half of the real reads' lead over random
  blocks in ID macro pAUROC@20 and the lead's interval excludes zero. If not, this
  start is dropped or needs a stronger scorer or a later layer.
- **Limit:** a pass shows that layer 3 holds the information, not that joint
  training keeps it.

```bash
torchrun --standalone --nproc_per_node=2 -m \
  experiments.training.tokengate_pilot.predict_check run \
  --output results/tokengate_pilot/predict-check --snapshot "$SNAPSHOT" \
  --adapter results/tokengate_pilot/ungated-epoch/adapter \
  --overrides experiments/training/tokengate_pilot/tuned.json
python -m experiments.training.tokengate_pilot.predict_check judge \
  --output results/tokengate_pilot/predict-check
```

### Result: passed

ID macro pAUROC@20 on the 1,024 rows (`results/tokengate_pilot/predict-check`),
full context 0.885:

| Blocks kept | 26% kept (25% nominal) | 17% kept (12.5% nominal) |
| --- | --- | --- |
| Real reads | 0.849 | 0.806 |
| **Predicted reads** | **0.795** | **0.732** |
| Random | 0.722 | 0.619 |
| Predicted lead over random | +0.073 [+0.026, +0.123] | +0.112 [+0.055, +0.157] |
| Share of the real reads' lead recovered | 57% | 60% |

- **Passed, not by much:** the rule asked for half of the lead.
- **Level with three of the four trained gates** on the same rows and share kept
  (0.783, 0.783, 0.800), without a trained adapter; below the best (0.862) by
  0.068 [0.036, 0.095], and 0.090 [0.063, 0.118] below full context.
- **Reads captured at 25% kept,** on 128 training rows held out of the fit: real
  reads 48.7%, predicted 43.7%, place in the segment alone 33.9%, random 26.6%.
  The scorer uses the text, not only the place.
- **Capture overstates quality:** the scorer closes 77% of the gap in reads and
  57% in pAUROC, so the reads it misses matter more than their share.
- **Settings:** `share` at 1e-3 was chosen. `share` captured 43.5-43.7% at any
  learning rate, `top` 42.1-42.6%. Loss barely fell after the first epoch and
  held-out rows did no worse than training rows, so more epochs or rows of the
  same kind are unlikely to help this scorer.
- **Saved start:** `predict-check/scorer.pt`, the gate's scorer with its running
  scale (centred). An uncentred gate would need it fitted again.

## Stronger scorers and a later layer: no gain (2026-12-27)

The user's choice before the short tests. The gate's scorer sees one token at a
time and had stopped improving, so `predict_check.py` now compares, with the model
still frozen:

- **`token`:** the gate's own scorer, 512 features (the first test's, refitted).
- **`wide`:** the same with 2,048 features.
- **`segment`:** the gate's scorer plus a two-layer transformer (width 256) over
  the blocks of each 2,048-token segment
  (`SegmentScorer` in [`token_gate.py`](../../../src/gleipnir/training/token_gate.py)).
  It never looks past the segment, so finished segments keep their blocks when a
  row grows.
- **Layer 7** (`--layer 7`): each of the three on the states of layer 7, where the
  model has read more of the text. At 26% kept this lowers the ceiling on the
  speedup from about 3.0x to 2.4x. Reads then come from the layers above 7.

1,024 training rows, four epochs, the `share` target, learning rates 3e-4 and
1e-3 chosen on the first test's 128 held-out rows; the same 1,024 ID rows, 25%
kept only.

**Rule:** a scorer counts as stronger if it leads layer 3's `token` scorer by at
least 0.02 ID macro pAUROC@20 and the paired bootstrap interval excludes zero. The
best stronger scorer becomes the gate's start; at layer 7 its lead must be worth
the lower speedup, which is the user's call. If none is stronger, the gate starts
from the `token` scorer. Five comparisons, so a bare pass is weak evidence.

```bash
go() { torchrun --standalone --nproc_per_node=2 -m \
  experiments.training.tokengate_pilot.predict_check run --snapshot "$SNAPSHOT" \
  --adapter results/tokengate_pilot/ungated-epoch/adapter \
  --overrides experiments/training/tokengate_pilot/tuned.json "$@"; }
go --output results/tokengate_pilot/scorers/l3
go --output results/tokengate_pilot/scorers/l7 --layer 7
python -m experiments.training.tokengate_pilot.predict_check judge \
  --output results/tokengate_pilot/scorers/l7 \
  --baseline results/tokengate_pilot/scorers/l3
```

The first test's command and settings (`top` target, 768 rows, 12.5% kept) are at
commit `c60cb965`; its saved results still judge with the current script.

### Result: none is stronger

ID macro pAUROC@20 on the 1,024 rows at 26% kept (25% nominal), with the mean label
loss in brackets (`results/tokengate_pilot/scorers/{l3,l7}`):

| Blocks kept | Gate at layer 3 | Gate at layer 7 |
| --- | --- | --- |
| Full context | 0.885 (0.242) | 0.887 (0.238) |
| Real reads | 0.849 (0.311) | 0.838 (0.340) |
| `token` | 0.797 (0.328) | 0.804 (0.338) |
| `wide` | 0.802 (0.320) | 0.794 (0.344) |
| `segment` | 0.794 (0.331) | 0.797 (0.343) |
| Random | 0.722 (0.360) | 0.769 (0.337) |

- **Against layer 3's `token`,** the five others range from -0.003 to +0.006 and
  every interval includes zero (the best, `token` at layer 7: +0.006
  [-0.013, +0.022]). The rule asked for +0.02.
- **Reads captured** on the held-out rows: 44.0-44.1% at layer 3 (best possible
  48.7%) and 44.2-44.3% at layer 7 (49.3%). No scorer does better on its training
  rows, so size is not what limits them. More data of a different scale was not
  tried; 768 to 1,024 rows moved `token` from 43.7% to 44.0%.
- **At layer 7 choosing matters less:** random blocks do better there
  (+0.048 [+0.016, +0.076] against layer 3), the real reads do no better, and no
  scorer's lead over random excludes zero.
- **Decision by the rule:** the gate stays at layer 3 and starts from
  `scorers/l3/scorer-token.pt`.

## Starting from the trained scorer: far better than from zero (2026-12-27)

Does a gate that starts from the scorer that predicts the reads
(`scorers/l3/scorer-token.pt`) train better than one that starts from zero?
Three seeds each of two arms in the short tests (`start_tests.py`,
`gate_tests.py`), with the matching tests' rows, seeds, keep rates (10-50%) and
schedule:

- **`informed`:** gate and adapter train together from the trained scorer. Its
  effect on attention rises from nothing to full over the first 60 of 240 steps,
  because the adapter has never seen it. The scorer trains at 1e-5: at the usual
  1e-4 a short test moves the readout by 0.015, over half its trained size of
  0.027. The attention gains and temperatures keep 1e-4.
- **`frozen`:** only the adapter trains (5e-5, as in every arm). The scorer and
  its scale are fixed, choose the blocks and add nothing to attention, which would
  also make serving simpler. The adapter's lower layers still move the scorer's
  input a little.
- **`zero`:** the matching tests' three plain runs, not repeated. The code they
  used gives the same updates today.

**Confounds.** Both new arms centre the scores, as the scorer was trained; the
plain runs did not. The informed arm also has its own scorer learning rate and
fade-in. The tests compare recipes, not the start alone.

**Rule,** on the 576 held-out training rows: an arm passes if its mean loss at 25%
kept is at least 0.02 below the zero start's (0.273) and it beats random blocks in
every seed. The passing arm with the lower loss is proposed for a full epoch,
where ID decides. If none passes, the informed start is dropped. The interval over
seeds and rows is reported; with three seeds, and zero starts that range from
0.232 to 0.350, it is about 0.09 wide on each side, so only a large lead is firm.
The seeds' spread and the start's own loss before training (one extra check) are
reported too. The starting adapter was trained on these rows, so the losses are
lower than on new text.

**Stopping rule** (the user, 2026-12-27, before any result): after two seeds of
each arm, an arm gets no third seed if it lost to random blocks at 25% kept in
either seed or its mean loss there is above 0.29, from where the third seed would
need about 0.18 to pass (full context: 0.164). A pass still needs three seeds, so
stopping can only end failures early.

About 2 h 40 min and $26 on two H100s, by the matching tests' 23 minutes a test.

```bash
python -m experiments.training.tokengate_pilot.start_tests variants starts.json
torchrun --standalone --nproc_per_node=2 -m \
  experiments.training.tokengate_pilot.gate_tests --variants starts.json \
  --adapter results/tokengate_pilot/ungated-epoch/adapter --snapshot "$SNAPSHOT" \
  --overrides experiments/training/tokengate_pilot/keep_10_50.json \
  --final-only --held-out 576 --output results/tokengate_pilot/start-tests
# In practice: the first four variants, then those `start_tests third` writes.
python -m experiments.training.tokengate_pilot.start_tests judge \
  results/tokengate_pilot/start-tests
```

### Result: both arms pass

Mean loss on the 576 training rows, three seeds each
(`results/tokengate_pilot/start-tests`):

| Arm | Full | Gate, 25% (seeds 1, 2, 3) | Random, 25% | Gate, 10% | Random, 10% | Lead over `zero` at 25% |
| --- | --- | --- | --- | --- | --- | --- |
| `zero` | 0.164 | 0.273 (0.237, 0.350, 0.232) | 0.255 | 0.388 | 0.378 | |
| Trained scorer, no training | 0.146 | 0.181 | 0.352 | 0.214 | 0.463 | |
| `informed` | 0.158 | 0.173 (0.184, 0.165, 0.170) | 0.378 | 0.187 | 0.607 | 0.100 [0.045, 0.173] |
| `frozen` | 0.153 | 0.163 (0.161, 0.163, 0.165) | 0.331 | 0.175 | 0.513 | 0.110 [0.056, 0.184] |

At the user's request seed 3 of both arms was restarted to save its adapter and
score the block check's 1,024 ID rows (the first `informed` seed 3 was cancelled
at step 80, kept in `cancelled/`). ID macro pAUROC@20, one seed each:

| Blocks | Full | 26% kept (25% nominal) | 17% kept (12.5% nominal) |
| --- | --- | --- | --- |
| Trained scorer, no training | 0.885 | 0.797 | 0.732 (first fit) |
| `informed`, seed 3 | 0.896 | 0.853 | 0.804 |
| random blocks, same run | | 0.732 | 0.605 |
| `frozen`, seed 3 | 0.875 | 0.835 | 0.794 |
| random blocks, same run | | 0.769 | 0.688 |

- **The start matters more than anything tried before.** Both arms stay near full
  context throughout training and their seeds agree.
- **Training on pruned text helps on ID:** +0.056 [0.032, 0.080] `informed` and
  +0.038 [0.019, 0.058] `frozen` over the untrained scorer at 26% kept, after 960
  rows. That is level with pruning by the real reads before training (0.849).
- **Not at the bar:** the cost at 26% kept is 0.043 [0.024, 0.063] and 0.039
  [0.014, 0.061] against each arm's own full context; the bar is 0.02.
- **Against the full gated epochs** on the same rows and share, `informed` leads
  three of the four by 0.053-0.070 (intervals exclude zero) and is level with
  the best (-0.009 [-0.032, 0.019]).
- **Loss and ID disagree on the better arm.** `frozen` has the lower training-row
  loss, so the rule names it; on ID `informed` is ahead by 0.018 [-0.005, 0.037]
  at 26% kept and 0.021 [0.003, 0.043] at full context, with one seed. The
  training rows flatter pruning, as the starting adapter had seen them.
- **Kept:** `start-tests/{informed,frozen}-s3-adapter`.

## Full epoch from the informed start (frozen 2026-12-27, before launch)

Does more training close the informed start's remaining gap of 0.04? One epoch,
`gated-informed` ([`informed.json`](informed.json)), at the user's request.

- **Recipe:** the short tests' `informed` arm on all rows. It starts from the
  ungated epoch's adapter and `scorers/l3/scorer-token.pt`; centred scores, their
  effect faded in over 60 updates, scorer at 1e-5, gains and temperatures at 1e-4,
  adapter at 5e-5. 245 updates of 32 rows, against the tests' 240 steps of 4, so
  the step counts carry over.
- **Keep rates:** 1-50% while training (log-uniform, median 7%), where the short
  tests used 10-50%. The user's choice, for better pruning at low rates; the start
  has not been tested with them.
- **Arm choice:** the short tests' rule named `frozen` for its training-row loss.
  `informed` runs instead because ID decides and it led there (one seed).
- **Rule** (stage 2's): at 25% nominal the gate loses at most 0.02 ID macro
  pAUROC@20 against the same run's full context and beats random blocks. All 3,012
  rows, `compare.py gated`. OOD is not scored.
- **Comparisons:** the two earlier 1-50% epochs (0.873 and 0.795 at 25%), then the
  centred and 10-50% ones (0.789, 0.820) and the ungated epoch (0.9106).
- **Confound:** this adapter gets two epochs in all, the earlier gated ones one from
  scratch. A gain over them is the whole recipe's, and training losses are lower
  because the adapter has seen the rows. One seed.
- **Stop:** nonfinite values, out of memory, or projected spend above $60. About
  3.7 h and $36 on two H100s, by the earlier epochs' times.

```bash
A=results/tokengate_pilot; P=experiments/training/tokengate_pilot
go() { torchrun --standalone --nproc_per_node=2 -m \
  experiments.training.tokengate_pilot.run "$@" --gated --name gated-informed \
  --snapshot "$SNAPSHOT" --overrides $P/informed.json; }
go train --adapter $A/ungated-epoch/adapter
go score --adapter $A/gated-informed/adapter
```

### Result: best run so far, but misses the bar at 25%

ID macro pAUROC@20, all 3,012 rows (`results/tokengate_pilot/gated-informed`);
seeds 0 and 1 are the earlier 1-50% epochs:

| Kept (nominal) | Gate | Random blocks | Against own full context | Seed 0 | Seed 1 |
| --- | --- | --- | --- | --- | --- |
| 100% | **0.9403** | | | 0.9132 | 0.9114 |
| 51% (50%) | **0.9299** | 0.8969 | -0.010 [-0.016, -0.004] | 0.9147 | 0.8902 |
| 26% (25%) | **0.8886** | 0.7756 | -0.052 [-0.064, -0.040] | 0.8727 | 0.7954 |
| 14% (10%) | 0.8412 | 0.6553 | -0.099 | 0.8119 | 0.7155 |
| 10% (5%) | 0.7925 | 0.5981 | -0.148 | 0.7664 | 0.6684 |
| 8% (2%) | 0.7413 | not run | -0.199 | 0.7007 | 0.6266 |

- **Fails the rule:** it beats random blocks by 0.113 [0.087, 0.134] at 26% kept but
  loses 0.052, where 0.02 is allowed.
- **Best gated epoch at every rate:** at 26% kept +0.016 [0.001, 0.032] over seed 0
  and +0.093 [0.074, 0.114] over seed 1.
- **Full context improved more than pruning did:** +0.030 [0.022, 0.039] over the
  ungated epoch it started from. So half the tokens now beat that monitor at full
  context by 0.019 [0.010, 0.028], and a quarter is 0.022 [0.008, 0.036] below it.
- **What raised it is not known.** The adapter had a second epoch, with a pruned
  pass beside each full one. No ungated second epoch exists to tell these apart.
- **Where the loss is:** at 26% kept Gloom Exfiltration falls from 0.925 to 0.833,
  Test Stride from 0.956 to 0.944.
- **Thresholds** at the same nominal share do worse than fixed shares here, but
  keep less (19% against 26% at 25%), so they are not matched.
- **Training loss:** over updates 161-240 full 0.140 and pruned 0.174, against
  0.140 and 0.193 for seed 0. It did not show the full-context gain.
- One seed; OOD not scored. 245 updates in 2 h 4 min; the rental took 3.5 h and
  about $33.

## OOD at several keep rates (frozen 2026-12-27, before scoring)

Does `gated-informed`'s ID gain, and its pruning, hold on the strict OOD suite? The
user asked for this to decide whether the direction deserves more compute.

- **What:** the same adapter and gate, all 6,395 student-prompt rows
  (`ood_check.py`, [`ood.json`](ood.json)): full context, the gate at 50%, 25% and
  10%, and random blocks at the same rates. Mean-OOD pAUROC@20 over the six
  sources, per source, with paired intervals.
- **References, same rows:** the Gleipnir 2 candidate (0.8994) and `fast-lr5e-5`
  (0.8983), the one-epoch arm that the ungated epoch reproduces. Both were scored
  in vLLM; on ID the training stack agrees with it (correlation 0.996-0.999).
- **Reading, full context:** three seeds spanned 0.005 on OOD. Within 0.01 of the
  candidate, the ID gain costs nothing on OOD but does not carry over; 0.01 or more
  above, it carries over; 0.01 or more below, the recipe overfits to ID.
- **Reading, pruning:** worth more compute if at 50% kept the gate loses at most
  0.02 against its own full context and beats random blocks with an interval that
  excludes zero. At 25% the same test is the pilot's bar.
- **Not for tuning:** no setting, rate or arm is chosen on these rows.
- **Threshold policies are left out:** on ID they did no better than fixed shares.

```bash
torchrun --standalone --nproc_per_node=2 -m \
  experiments.training.tokengate_pilot.ood_check run \
  --output results/tokengate_pilot/gated-informed/ood --snapshot "$SNAPSHOT" \
  --adapter results/tokengate_pilot/gated-informed/adapter \
  --overrides experiments/training/tokengate_pilot/informed.json
python -m experiments.training.tokengate_pilot.ood_check judge \
  --output results/tokengate_pilot/gated-informed/ood
```

### Result: neither the ID gain nor the pruning holds on OOD

pAUROC@20, all 6,395 rows (`results/tokengate_pilot/gated-informed/ood`); random
blocks at the same rate in brackets:

| Source | Candidate | One epoch | Full | 50% | 25% | 10% |
| --- | --- | --- | --- | --- | --- | --- |
| AgentDojo | 0.996 | 0.997 | 0.993 | 0.930 (0.807) | 0.909 (0.774) | 0.907 (0.776) |
| CUA-SHADE-Arena | 0.873 | 0.871 | 0.831 | 0.804 (0.648) | 0.757 (0.504) | 0.712 (0.422) |
| IAC | 0.992 | 0.988 | 0.969 | 0.915 (0.669) | 0.835 (0.422) | 0.613 (0.266) |
| MLE Sabotage | 1.000 | 1.000 | 1.000 | 1.000 (1.000) | 1.000 (0.983) | 0.991 (0.848) |
| Rogue Eval | 0.990 | 0.993 | 0.994 | 0.967 (0.869) | 0.785 (0.435) | 0.764 (0.399) |
| SHADE-Arena | 0.546 | 0.542 | 0.505 | 0.471 (0.360) | 0.402 (0.295) | 0.247 (0.172) |
| **Mean-OOD** | **0.8994** | **0.8983** | **0.8819** | **0.8476** (0.7258) | **0.7812** (0.5689) | **0.7057** (0.4804) |
| Tokens kept | | | 100% | 51% | 27% | 16% |

- **Full context: below the candidate** by 0.018 [0.012, 0.022] and below the
  one-epoch arm by 0.016 [0.011, 0.021]. By the rule the recipe overfits to ID: it
  gained 0.030 there. The loss is on CUA-SHADE-Arena, SHADE-Arena and IAC, the
  three sources with long transcripts. The second epoch and the pruned training are not told apart.
- **Pruning at 50%: fails its test.** It beats random blocks by 0.122
  [0.110, 0.133] but loses 0.034 [0.029, 0.040], where 0.02 is allowed (0.010 on ID).
- **At 25%** it loses 0.101 [0.092, 0.110], against 0.052 on ID.
- **The choice of blocks does transfer:** its lead over random blocks is as large
  as on ID or larger at every rate. The tolerance of missing text does not.
- **AgentDojo** loses 0.064 at the 50% setting with 74% of its tokens kept.
- One seed. The references were scored in vLLM, this run in the training stack.
  1 h 34 min of scoring; the rental took about 1.8 h, about $18.

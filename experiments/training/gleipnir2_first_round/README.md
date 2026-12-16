# First Gleipnir 2 round: recipe stability, then learning rate

Status: frozen 2026-12-15 before launch; running. Plan:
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

## Commands (on the Pod)

```bash
bash experiments/training/gleipnir2_first_round/setup_pod.sh
/root/qwen4-train/bin/python -m experiments.training.gleipnir2_first_round.run check
bash experiments/training/gleipnir2_first_round/sequence.sh fast-lr5e-5 bringup-lr5e-5
python -m experiments.training.gleipnir2_first_round.compare
```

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

**`bringup-lr5e-5`** started 01:18; its first three losses match the fast
arm's (0.220/0.522/0.300 against 0.220/0.545/0.286).

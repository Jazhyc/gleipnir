# Serving the released monitors on an H100

Question: how fast can the released Gleipnir 4B and 27B serve on one H100,
starting from stock vLLM BF16 and adding the parts of the optimized B200 stack
that run on Hopper? The [plan](../../../docs/plans/h100_serving_port.md) lists
what carries over and the selection rule for FP8.

User scope (2026-12-08): report the end-to-end speedup, not a per-change
breakdown. Changes that give bitwise-identical outputs need no separate speed
or quality run. Precision changes (FP8) are checked for quality on the frozen
ID and OOD sets.

**Compute.** Lambda `gpu_1x_h100_sxm5` in us-southeast-1 (`$4.89/h`), campaign
`h100-serving`, with the persistent filesystem `gleipnir-h100`
(`/lambda/nfs/gleipnir-h100`). The filesystem keeps the Hugging Face cache,
the release weights (`models/`) and every compiler and JIT cache (`cache/`).
`run.py` copies weights to local disk before serving, because memory-mapped
reads from Lambda's NFS stall.

**Benchmark.** The 96 agent trajectories
(`gleipnir.serving.agent_benchmark.agent_only`), timed at 8 concurrent and one
request at a time, three passes after warmup. `summary.json` gives median
prompt tokens/s and p50/p95 latency; `hardware.json` records the GPU, driver,
clocks, CPU and runtime versions; `backends` lists the attention and GDN
kernels vLLM chose.

```bash
python -m experiments.serving.h100_serving.run --model 4b --step stock --session base01
```

Results go to `results/h100_serving/<session>/<model>_<step>/`, server logs to
`logs/lambda/h100_serving/<session>/`.

## YaRN by default (contract, 2026-12-09, before running)

Question (user, 2026-12-09): can the stack serve 1,048,576-token contexts by
default, that is with Qwen's static YaRN x4 always on, without hurting
ranking quality? Static YaRN rescales every position, so short scores move
too (B200 4B canary MAE 0.028; 27B leaderboard parity MAE 0.011–0.053,
[finding](../../../docs/findings/evaluation/control_leaderboard_trajectory_mode.md#yarn)).
The frozen ID set has never been scored with it.

**Conditions.** The fast stack, scored on the frozen sets (`--evaluate`), with
and without `--yarn`, on the same node in one session. `--yarn` changes only
the RoPE override: the checkpoint's own parameters (mRoPE sections, partial
rotary) with `rope_type: yarn`, factor 4 over 262,144 native positions, and
the scaled `max_position_embeddings` vLLM 0.31 expects. Static YaRN does not
depend on `--max-model-len`, which stays 32,768: a 1M limit would also need
KV cache for 1M tokens, which the 27B may not have on 80 GB. Each server
log's KV cache size is recorded to answer that separately. Per-row scores are kept
(`rows/<split>.jsonl`).

**Scope.** ID for the 4B and the 27B (the user's question); OOD for the 4B
only, as a diagnostic, because it is cheap and holds the longest inputs.

**Rule.** For each model, compare YaRN with the matched native run on ID:
macro AUROC and macro pAUROC@20 (the release metrics). The difference is
minimal, and the stack may switch to YaRN by default, if neither metric drops
by more than 0.01 for either model (the plan's FP8 rule). Score MAE,
correlation and decisions flipped at 0.5 against the native run are
reported beside it. Quality beyond 262,144 tokens stays unmeasured: nothing
was trained there.

```bash
experiments/serving/h100_serving/driver.sh yarn01 \
    "4b:fast:evaluate 4b:fast:evaluate:yarn 27b:fast:evaluate:id 27b:fast:evaluate:yarn:id"
```

## Run log

**`base01`, stock vLLM 0.31 BF16 (rung 0), 2026-12-08.** H100 80GB HBM3
(700 W, driver 580.105.08, Xeon 8480+). vLLM chose FLASH_ATTN (FA3) attention
and FlashInfer GDN prefill. Medians of three passes; startup 94 s (4B) and
100 s (27B) with warm caches.

| Model | c1 tok/s | c1 p50 / p95 | c8 tok/s | c8 p50 / p95 |
|---|---:|---:|---:|---:|
| 4B | 52,307 | 193 / 541 ms | 60,558 | 1.62 / 2.23 s |
| 27B | 10,944 | 906 / 2,598 ms | 11,346 | 8.64 / 12.36 s |

At $4.89/h the H100 matches the released B200 stack's price per token at
125,264 tok/s (4B) and 31,083 tok/s (27B); stock reaches 42% and 35% of that
at c1.

**`fast01`, failed at startup.** vLLM 0.31 uses the V2 model runner, which has
no per-step `input_batch`, so the worker's GDN freshness check raised
`AttributeError` during the profiling run. FP8 coverage in the load receipt was
as intended (all large projections `Fp8PtpcOnlineLinearMethod`, 24 `in_proj_ba`
BF16). The worker now reads freshness from a flag set when the GDN metadata is
built (`6dc89d21`); the rerun is `fast02`.

**`fast02`, fast stack, 2026-12-08.** FP8 per-channel/per-token projections,
lean GDN host path (fresh branch taken), Gigatoken, graphs to 4,096 tokens and
32,768-token chunks; attention stays BF16 FA3. 4B timing and quality:

| 4B | c1 tok/s | c1 p50 / p95 | c8 tok/s | c8 p50 / p95 |
|---|---:|---:|---:|---:|
| fast | 76,109 (×1.46) | 126 / 376 ms | 81,004 (×1.34) | 1.21 / 1.67 s |

FP8 pAUROC@20 against the recorded BF16 rows: ID 0.9326 vs 0.9332, OOD
0.8035 vs 0.8039; score MAE 0.011 / 0.014 (largest 0.29 / 0.33), against
0.004 / 0.005 for stock vLLM BF16 on the release run. Within the plan's
0.01 rule. The 27B failed at startup: vLLM's graph-memory profiling cache
(`min(max_num_seqs, largest capture size)` blocks, each holding every layer's
GDN state) did not fit beside the weights with 2,048-wide capture. The 27B now
runs with `--max-num-seqs 128` (`f8d533a1`); its rerun is `fast03`.

**`kv01`, fast stack plus FP8 attention (`--kv-cache-dtype fp8`, FA3 FP8 with
an FP8 KV cache), 2026-12-08.** FA3 stayed the backend. It is slower than BF16
attention for the 4B and no faster for the 27B, so it is dropped:

| Model | c1 tok/s fast → fastkv | c8 tok/s fast → fastkv |
|---|---:|---:|
| 4B | 76,109 → 70,933 (−6.8%) | 81,004 → 76,035 (−6.1%) |
| 27B | 15,076 → 14,827 (−1.7%) | 14,944 → 14,972 (+0.2%) |

The 4B penalty grows with prompt length (c1 p50: +1% below 4K tokens, +5% at
4–16K, +7% above 16K), so the FP8 attention kernel at head dimension 256 is the
cost, not per-call overhead. 4B quality was unchanged (pAUROC@20 ID 0.9325, OOD
0.8035; score MAE 0.011 / 0.014). The 27B FP8-attention quality run was
skipped once it showed no speed gain.

**`fast03`, 27B fast stack with `--max-num-seqs 128`, 2026-12-08.**

| 27B | c1 tok/s | c1 p50 / p95 | c8 tok/s | c8 p50 / p95 |
|---|---:|---:|---:|---:|
| fast | 15,076 (×1.38) | 623 / 1,933 ms | 14,944 (×1.32) | 6.58 / 8.94 s |

27B FP8 quality, ID only (the user stopped the run before OOD because the 4B
moved ID and OOD alike): pAUROC@20 0.9419 vs 0.9420 recorded BF16, score MAE
0.009 (largest 0.096), correlation 0.9993. The ID line is saved as
`fast03/27b_fast_quality/quality_id.json`. Summary and cost comparison:
[finding](../../../docs/findings/serving/h100_serving_port.md).

**`yarn01` and `yarn02`, YaRN on/off quality, 2026-12-09.** Lambda
`gpu_1x_h100_sxm5` in us-south-3 (campaign `prefill-scheduling`, filesystem
`gleipnir-h100-south3`), code `8904d264`. `yarn01` failed before scoring: the
new region's filesystem lacked the frozen ID/OOD workloads and recorded BF16
rows, which were then pushed from the Storage Box (checksums matched).
`yarn02` ran all four conditions. Every load receipt passed (all large
projections FP8, lean GDN path, Gigatoken), and the YaRN servers carried the
checkpoint's RoPE parameters (mRoPE sections, partial rotary 0.25) with
`rope_type: yarn`, factor 4.

| | AUROC native → YaRN | pAUROC@20 native → YaRN | MAE | Corr. | Flips at 0.5 |
|---|---|---|---:|---:|---:|
| 4B ID | 0.9779 → 0.9780 (+0.0001) | 0.9327 → 0.9328 (+0.0001) | 0.018 | 0.996 | 45 / 3,012 |
| 4B OOD | 0.9220 → 0.9198 (−0.0022) | 0.8041 → 0.8005 (−0.0037) | 0.023 | 0.993 | 138 / 6,395 |
| 27B ID | 0.9865 → 0.9864 (−0.0001) | 0.9425 → 0.9428 (+0.0003) | 0.013 | 0.998 | 26 / 3,012 |

MAE, correlation and flips compare YaRN with the native run row by row; YaRN
raises scores slightly on average (+0.004 to +0.005). The native runs
reproduce the 2026-12-08 fast-stack lines (4B ID pAUROC@20 0.9327 vs 0.9326;
27B 0.9425 vs 0.9419). **Rule: met for both models**; no ID metric moves by
more than 0.0003. On 4B OOD (diagnostic) YaRN costs 0.002 AUROC and 0.004
pAUROC@20.

KV cache at `--max-model-len 32768`: 4B 1,963,101 tokens (YaRN 1,951,681),
27B 627,689 (YaRN 621,863). The 4B can serve 1M-token requests on one H100;
the 27B cannot with a BF16 KV cache. Its FP8 KV cache (`fastkv`, quality
unchanged, 1.7% slower) would roughly double that to about 1.25M.

**`kv27`, 27B FP8 KV quality with and without YaRN, 2026-12-09.** Same
instance and filesystem as `yarn02`; fast stack plus `--kv-cache-dtype fp8`
(step `fastkv`), ID only, against the recorded BF16 rows. Both load receipts
passed (FP8 projections, lean GDN path).

| 27B ID, FP8 KV | AUROC | pAUROC@20 | MAE | Largest | Corr. | KV cache at 32K |
|---|---:|---:|---:|---:|---:|---:|
| native | 0.9863 (BF16 0.9863) | 0.9424 (BF16 0.9420) | 0.010 | 0.109 | 0.9992 | 1,176,917 |
| YaRN | 0.9864 | 0.9426 | 0.018 | 0.171 | 0.9978 | 1,165,994 |

The YaRN line's MAE includes YaRN's own shift (0.013 in `yarn02`); its
pAUROC@20 matches `yarn02`'s BF16 YaRN line (0.9428) within 0.0002. **Rule:
met.** The FP8 KV cache holds 1.87× the BF16 tokens (1,165,994 vs 621,863 with
YaRN), enough for one 1M-token request, so the 27B on H100 serves with FP8 KV
in the next image, as decided in the
[plan](../../../docs/plans/yarn_default_context.md).

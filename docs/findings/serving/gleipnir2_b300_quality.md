# On the B300, 4-bit projections cost OOD quality and FP8 ones do not

Status: completed.
Date: 2026-12-31.

Seed 2's NVFP4 export scored once on ID and OOD through the version 2 image's server
(vLLM 0.36.0, one B300, no prefix caching), under a
[rule frozen beforehand](../../../experiments/serving/gleipnir2_h100/README.md#id-and-ood-on-the-b300s-nvfp4-stack-user-2026-12-31-frozen-before-its-runs).
Results: `results/gleipnir2_b300/quality/`.

| Macro pAUROC@20 | BF16 merge | H100 (FP8) | B300, 4-bit table | B300, BF16 table |
|---|---:|---:|---:|---:|
| ID (at least 0.9107) | 0.9207 | 0.9185 | **0.9242** | 0.9236 |
| OOD (a drop over 0.01 is a cost) | 0.8994 | 0.8973 | **0.8881** | 0.8849 |

- **ID passes; OOD shows a cost** of 0.0114 (paired bootstrap over rows, 95%: 0.007 to 0.016).
  With the BF16 table it is 0.0145 (0.010 to 0.018).
- **The 4-bit n-gram table is not the cause.** It scores 0.003 above the BF16 table on OOD and
  0.0005 on ID, and frees 27 GiB. On quality nothing speaks against it.
- **The drop is broad:** SHADE-Arena 0.546 to 0.516, IAC 0.992 to 0.977, CUA-SHADE-Arena
  0.873 to 0.863, Rogue Eval 0.990 to 0.980, AgentDojo 0.996 to 0.993. AUROC does not fall (0.956
  against 0.952), so the loss is at low false-positive rates.
- **Scores shift down**, as on the adopted stack in December: at 0.5, OOD recall is 0.82
  (0.87) and FPR 0.021 (0.042); ID recall 0.90 (0.94) and FPR 0.043 (0.084).
- **Likely cause: the NVFP4 dense projections.** Training saw NVFP4 experts but BF16
  projections. In December, quantizing the projections alone moved the mean ID score by
  0.059, and the experts alone by 0.018
  ([record](../../../experiments/serving/qwen4_latency/README.md)). OOD was never
  run with the experts alone, so this is not isolated.

**Quoted control tokens.** All 1,499 Rogue Eval transcripts quote control tokens such as
`<|im_end|>`. Sent as text, the server reads them as real ones, as its documentation
says; sent as token ids they stay text, which is what every evaluation measures. The first OOD
pass stopped at such a row and was resumed with ids for these prompts. The tokens of all other
rows are identical either way.

## FP8 projections instead (same day)

Four versions of seed 2 with NVFP4 experts and the 4-bit table on one B300, under a
[rule frozen beforehand](../../../experiments/serving/gleipnir2_h100/README.md#projections-that-keep-ood-quality-on-the-b300-user-2026-12-31-frozen-before-its-runs).
Results: `results/gleipnir2_b300/projections/`.

| Projections | Tokens/s, 96 trajectories | Median | ID | OOD |
|---|---:|---:|---:|---:|
| NVFP4 (as above) | 170.6K | 61 ms | 0.9242 | 0.8881 |
| **FP8 blocks, the H100's tensors** | **155.3K** | 66 ms | **0.9202** | **0.8963** |
| FP8, fixed activation scales | 153.4K | 67 ms | not scored | not scored |
| BF16 | 142.2K | 72 ms | not scored | not scored |

- **The H100's FP8 projections pass both** and were scored first, as the fastest candidate. OOD drops
  0.0031 (95%: 0.0005 to 0.0054), and is 0.008 (0.004 to 0.012) above NVFP4 projections.
  This isolates the cause: only the projections differ.
- **Released** as `Jazhyc/Gleipnir-2-35B-NVFP4` (user, 2026-12-31).
- **They cost 9% of the speed.** This host was the slower one: on the first one's 191K, the same ratio would
  give about 174K tokens/s, or $0.015 per million at $9.29/h (an estimate). The GPU cache
  is unchanged at 34.3M tokens.
- **256 agent sessions become tight.** They need about 31 s more work in 600 s, by the
  [cost per request](gleipnir2_b300_image.md) measured there 588 s in all. Not rerun.
- At 0.5, OOD recall is 0.85 (BF16 merge 0.87) and FPR 0.031 (0.042); scores move 0.035 on average.
- OOD chose among these versions, so 0.8963 is slightly optimistic; the first candidate passed,
  so nothing was picked by its OOD score.
- December's microbenchmark saw no gain from FP8 with per-request scales. It used
  other kernels (CUTLASS, per-channel weights); the server picks DeepGEMM for blocks.

## Host

The 96 trajectories of the first run scored exactly as in the
[stack check](gleipnir2_b300_image.md), at 174K tokens/s against 191K: this
host had another CPU (Xeon 6767P) and a load of about 40 from other tenants.

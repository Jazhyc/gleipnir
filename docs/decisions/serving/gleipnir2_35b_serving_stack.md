# Serve Gleipnir 2 35B on the round 4 kernels

Status: current.
Date: 2026-12-23.

User decision, 2026-12-23: adopt the round 4 stack for Gleipnir 2 35B, replacing
the one adopted on 2026-12-17. It is defined in
[`adopted_stack.json`](../../../experiments/serving/qwen4_latency/adopted_stack.json):
21 vLLM source patches, server options, environment and input checksums. The
model export (NVFP4 experts and projections) and the NVFP4 KV cache are unchanged.

| | 2026-12-17 stack | This stack |
|---|---:|---:|
| 96 trajectories, one at a time, caching off, prompt tokens/s | about 170K | 187.7K |
| USD per million prompt tokens, on demand | 0.0152 | **0.0138** |
| 1M-token prompt | 11.1 s | 10.3 s |
| ID macro pAUROC@20 / AUROC | 0.9241 / 0.9812 | 0.9236 / 0.9815 |
| ID recall / FPR at 0.5 | 0.905 / 0.046 | 0.898 / 0.046 |

The two speed columns come from different B300 Pods. Prices use the
[v1 basis](price_release_models_on_the_released_stack.md) at the B300's $9.29/h.

**What it means in use**

- **Fit thresholds on this stack.** Scores move by 0.027 on average against the
  previous one (max 0.46; 51 of 3,012 ID decisions flip at 0.5).
- **Prefix caching** works with it and changes no score of a fresh prompt. It
  costs about 1.8% on prompts that reuse nothing.
- **One request at a time** is the measured mode. With eight at a time, scores
  vary between identical runs (up to 0.28).
- **OOD (2026-12-31):** the stack loses 0.011 to 0.015 of Mean-OOD pAUROC@20
  ([finding](../../findings/serving/gleipnir2_b300_quality.md)); FP8 projections avoid that at 9% less speed. **The release uses those** (user, 2026-12-31):
  `Jazhyc/Gleipnir-2-35B-NVFP4` has NVFP4 experts, FP8 projections and an NVFP4 n-gram table.
- **Scope:** one B300, the pinned vLLM nightly and the NVFP4 projections. The released
  checkpoint was checked on stable vLLM 0.36.0, also on a
  [B200](../../findings/serving/gleipnir2_b200_image.md).

Evidence: [serving record](../../../experiments/serving/qwen4_latency/README.md),
rounds 2 to 4 and "ID check and cost". The compiled kernels are archived on the
Storage Box in `results/qwen4_latency/adopted_stack_2026-12-23/`.

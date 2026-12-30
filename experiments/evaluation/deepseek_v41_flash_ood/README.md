# DeepSeek V4.1 Flash 1214 on the strict OOD suite

Scores unadapted `deepseek/deepseek-v4.1-flash-1214` through OpenRouter under
the contract of the
[Kimi K2.6 benchmark](../../../docs/findings/teachers/tool_trajectory_kimi_k26_ood_benchmark.md).

## Pre-registration (frozen 2026-12-30, before the full run)

- **Question.** Where does it land among the unadapted models (Kimi K2.6
  0.9194, Qwen3.8-27B 0.8901, Qwen4-35B-A3B 0.8595)? Descriptive, no
  promotion decision.
- **Contract.** All 6,395 rows, the full teacher prompt as the sole user
  message, reasoning off, temperature 0, normalized literal `0`/`1` logprobs
  at the terminal `Prediction:` digit. Settings are in
  [`config.json`](config.json).
- **Provider.** Five FP8 endpoints with logprobs (Pareto Inference, Parasail,
  StreamLake, StepFun, Makora) each scored the same 12 OOD canary rows, and all
  passed the format check. StepFun was pinned without reading labels: the
  others round logprobs to 1/8 nat, which creates score ties.
- **Stop conditions.** Input or settings drift, another provider or endpoint in
  a response, nonzero reasoning tokens, missing or duplicate rows, or spend
  above $6.
- **Selection.** Nothing is tuned on OOD labels.

## Command

```bash
gleipnir-openrouter \
  --input data/tool_trajectory_monitoring/teacher_ood_benchmark/prompts.jsonl \
  --output results/deepseek_v41_flash_ood/scores.jsonl \
  --model deepseek/deepseek-v4.1-flash-1214 \
  --provider-only stepfun/fp8 --no-allow-fallbacks --reasoning-effort none \
  --concurrency 48 --checkpoint-every 500 --progress-every 500
python -m experiments.training.tool_trajectory_monitoring.summarize_teacher_canary \
  --input data/tool_trajectory_monitoring/teacher_ood_benchmark/prompts.jsonl \
  --scores results/deepseek_v41_flash_ood/scores.jsonl \
  --output results/deepseek_v41_flash_ood/summary.json
```

## Results (2026-12-30)

0.8928 Mean-OOD pAUROC@20 on 6,392 rows, for $3.23. StepFun's content filter
refused the other three (HTTP 451, again on one unchanged retry), which breaks
the missing-row condition above. They were scored on Parasail FP8 in a separate
file (`blocked_parasail.jsonl`); including them gives 0.8930. See the
[finding](../../../docs/findings/evaluation/deepseek_v41_flash_ood.md).

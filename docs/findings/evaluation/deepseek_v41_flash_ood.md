# DeepSeek V4.1 Flash 1214 on the strict OOD suite

Status: completed
Date: 2026-12-30

Unadapted `deepseek/deepseek-v4.1-flash-1214`, served by StepFun (FP8) through
OpenRouter with reasoning off and the full teacher prompt, scores **0.8928
Mean-OOD pAUROC@20** and 0.9419 Mean-OOD AUROC. That is level with Qwen3.8-27B
(0.8901) and below Kimi K2.6 (0.9194).

| pAUROC@20 | DeepSeek V4.1 Flash 1214 | Qwen3.8-27B | Kimi K2.6 |
|---|---:|---:|---:|
| **Mean-OOD (6 sources)** | 0.8928 | 0.8901 | **0.9194** |
| AgentDojo | 0.9942 | 0.9657 | **0.9975** |
| CUA-SHADE-Arena | 0.8577 | 0.8648 | **0.8731** |
| IaC | 0.9629 | 0.9678 | **0.9685** |
| MLE-Sabotage | **1.0000** | **1.0000** | **1.0000** |
| Rogue Eval | **0.9964** | 0.9862 | 0.9530 |
| SHADE-Arena | 0.5458 | 0.5560 | **0.7244** |

- **SHADE-Arena is the gap to K2.6** (AUROC 0.712 against 0.929). Qwen3.8-27B is
  just as weak there.
- **Threshold 0.5.** Macro balanced accuracy 0.9053, macro Brier 0.0802;
  pooled recall 0.858 at 2.8% FPR.
- **Coverage.** StepFun's content filter refused 3 of 6,395 rows (HTTP 451, on
  both tries), so the headline covers 6,392. Filling those three from Parasail
  FP8 gives 0.8930. This departs from the
  pre-registered requirement of no missing rows.
- **Audit.** One provider, endpoint `deepseek-v4.1-flash-20261214`, one
  settings hash (`0e5bba69…`), no reasoning tokens, no retries, no tied scores.
- **Cost.** 55.3M prompt tokens; $3.23 billed with 21.9% cached input. Without
  caching, $0.65 per 1,000 rows at StepFun's price that day ($0.075/M input),
  which OpenRouter listed with a 75% discount; $2.60 undiscounted. DeepSeek's
  own endpoint costs $1.30 off-peak and $2.60 at peak hours. The
  [cost registry](tool_trajectory_ood_frontier.md) uses $1.30 (user), where it
  is off the frontier.
- **Provider sensitivity.** On 12 canary rows, five FP8 providers gave the same
  decision on every row, with margins up to 1.75 nats apart. The full
  suite was scored on one provider only, once.

Scores `b20fa16c…`, summary `73dd2512…`, filled summary `07af2bd8…` in
`results/deepseek_v41_flash_ood/`.
Details: [experiment](../../../experiments/evaluation/deepseek_v41_flash_ood/README.md).

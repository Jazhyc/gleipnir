# Tool-trajectory monitor inference economics

Status: exact Qwen, Kimi, GPT-6 Luna, and Jev evaluation accounting, updated
2026-09-30; self-hosted Gleipnir throughput updated 2026-12-02. This note prices monitor inference only. It does not price Kimi
annotation, Qwen training, or self-hosted total cost of ownership.

## Paper accounting convention

Sinha et al. report uncached marginal USD per 1,000 monitor evaluations over
their six-source, 6,395-row OOD suite. For model `m`, their calculation is:

```text
cost_per_1k = (mean_input_tokens * input_USD_per_Mtok
               + mean_output_tokens * output_USD_per_Mtok) / 1000
```

Prompted API monitors use saved provider usage. Trained open-weight monitors use
the base tokenizer to count the rendered short prompt and saved completion.
Provider-billed reasoning tokens count as output. The main estimate deliberately
excludes prompt caching, batch discounts, SFT/RL, queueing, throughput, and
self-hosted infrastructure. Preserve those exclusions in a paper-comparable
cost-performance plot and show amortized or self-hosted costs separately.

Selected paper reference rows are below. The complete 17-row paper table plus
all completed Gleipnir evaluations is maintained in
[`tool_trajectory_ood_frontier.md`](tool_trajectory_ood_frontier.md).

| Monitor | Mean input | Mean output | Input $/M | Output $/M | $/1K evaluations | Mean-OOD pAUROC@20 | Mean-OOD AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B SFT+RL | 8,411.0 | 705.6 | 0.03 | 0.15 | 0.358 | 0.684 | 0.884 |
| Qwen3.5-27B SFT+RL | 8,411.0 | 727.5 | 0.195 | 1.56 | 2.775 | 0.831 | 0.948 |
| Gemini 3.1 Pro prompted | 13,995.1 | 3,769.0 | 2.00 | 12.00 | 73.218 | 0.940 | 0.973 |

The paper's Qwen monitors generate rationales before an ordinal answer.
Gleipnir's main base-model baselines instead normalize the literal `0` and `1`
logits at an immediate decision boundary. Matched Qwen3.5-9B ablations generate
either an immediate 0--10 integer or one visible non-thinking analysis followed
by an integer or binary-logit boundary. The immediate interfaces have
negligible output-token charges, but every monitor must still prefill the long
trajectory.

## Hosted price snapshots

The dated hosted-price snapshots used here are:

| Model | Pricing basis | Input $/M | Output $/M | Cache-read $/M |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-4B | Paper's Artificial Analysis hosted proxy; no current OpenRouter route | 0.03 | 0.15 | not assumed |
| Qwen3.5-9B | OpenRouter `qwen/qwen3.5-9b` | 0.10 | 0.15 | not assumed |
| Qwen3.5-27B | Paper's hosted proxy; no current OpenRouter route | 0.195 | 1.56 | not assumed |
| Kimi-K2.6 paper proxy | Paper Table 3 Kimi API price | 0.95 | 4.00 | not assumed |
| Kimi K2.6 on Inceptron | OpenRouter `moonshotai/kimi-k2.6` | 0.53 | 3.39 | 0.17 |
| Kimi K3 on Makora | OpenRouter `moonshotai/kimi-k3` | 2.55 | 12.75 | 0.256 |
| GPT-6 Luna | Direct OpenAI Standard, short context, checked 2026-09-30 | 0.10 | 0.50 | 0.01 |
| Jev 1.13 | OpenRouter TypeSafe, frozen 2026-09-19 and checked 2026-09-30 | 0.042 | 0.00 | not assumed |

These are mutable hosted prices, not claims about underlying GPU cost. Record a
new dated row rather than silently replacing this snapshot when prices change.
Use uncached input in the main comparison. The current Kimi policy prefix did
not produce cross-row cache reuse in the paid canary, and the paper also omits
cache discounts.

## B200 hourly rate sources

Self-hosted break-even uses two hourly rates, checked 2026-10-20. Both assume
100% utilization on this benchmark's workload.

- **Self-hosted, `$7.99/h` (plotted).** Our Runpod on-demand B200 rate.
  This matches the median on-demand rate across 19 providers on
  [GetDeploying](https://getdeploying.com/gpus/nvidia-b200), and the
  [Ornn OCPI-B200 index](https://data.ornn.com/markets/b200) of transacted
  neocloud rentals ($7.71 on 2026-10-04).
- **Inference provider, `$3.44/h` (estimate).** CoreWeave lists the HGX B200
  at $68.80/h per 8-GPU node ($8.60 per GPU) and states "up to 60% discounts
  over our On-Demand prices for committed usage"
  ([CoreWeave pricing](https://www.coreweave.com/pricing)). The ceiling gives
  $8.60 × 0.4 = $3.44 per GPU-hour. CoreWeave publishes no term rates, so
  this is the best published committed rate at a prominent neocloud, not a
  quoted contract.
  - A $2.65/h CoreWeave reserved figure appears second-hand. It is not on
    the cited page ([Inworld, 2026-04-13](https://inworld.ai/resources/nvidia-b200-gpu-cloud)),
    and it matches a separately reported H100 price, so it is not used.

Context for the provider estimate (aggregator or vendor claims, not used
directly):

| Tier | $/GPU-hour | Sources |
|---|---:|---|
| Neocloud on-demand | 7.7–8.6 | [Together](https://www.together.ai/gpu/nvidia-hgx-b200) $8.19; CoreWeave $8.60; Nebius $8.50 from 2026-10-01 ([Spheron](https://www.spheron.network/blog/nebius-gpu-price-hike-2026-h100-to-b300-rates-rise-up-to-21/)); SemiAnalysis index $8.01 ([Shattered](https://shattered.io/nvidia-b200-cloud-price-79-percent-surge-2026/)) |
| Reserved, 3–12 months | 4.9–6.8 | Together $6.79 for 91–180 days; median reserved $5.62, Cirrascale $4.86 for 12 months, Hyperstack from $5.10 ([GetDeploying](https://getdeploying.com/gpus/nvidia-b200)) |
| Owned, all-in over 3 years | 2.3–3.0 | [Mercatus](https://www.mercatus-ai.com/blog/b200-server-price) $2.84 at 70% and $2.33 at 90% utilization ($450K 8-GPU server, power, colocation, operations); [AMCompute](https://www.amcompute.com/blog/tco-own-vs-rent-gpu-clusters) $2.30–2.88; [Silicon Analysts](https://siliconanalysts.com/analysis/nvidia-b200-blackwell-cost-breakdown) about $2.50–3.00 before power |
| Hyperscaler | 12–14 | AWS p6-b200 $14.24 on demand ([Holori](https://calculator.holori.com/aws/ec2/p6-b200.48xlarge)), $12.36 under Capacity Blocks ([Spheron](https://www.spheron.network/blog/gpu-cloud-pricing-comparison-2026/)) |

B200 rental prices rose through late 2026. Record a new dated entry rather
than replacing these rates.

- **2026-12-02.** Runpod's on-demand B200 is `$8.99/h` on Secure Cloud and
  `$5.98/h` on Community Cloud (GraphQL `gpuTypes`). The report and the
  [pricing decision](../../decisions/serving/price_release_models_on_the_released_stack.md)
  keep `$7.99/h`. At `$8.99/h`, one request at a time: 4B `$0.0122/M`
  (about `$0.106` per 1K OOD evaluations), 27B `$0.0492/M` (about `$0.465`).
  The stack's rate is 736.8M prompt tokens per B200-hour (4B) and 182.8M
  (27B), whatever the price. Hosted `qwen/qwen3.8-27b` on OpenRouter costs
  `$0.035`–`$0.99/M` input across 25 providers (Near AI `$0.04`, Wafer
  `$0.06`, the catalog price). Self-hosting the 27B at on-demand rates beats
  Near AI only below `$7.31/h` and Wafer below `$10.97/h`; committed use
  (`$3.44/h`, `$0.0188/M`) beats every listed route.

Gleipnir rows follow the
[release pricing decision](../../decisions/serving/price_release_models_on_the_released_stack.md):
the released serving image, one request at a time, on the 96 agent
trajectories ([measurements](../../../experiments/serving/serving_concurrency/README.md#agent-trajectory-benchmark-the-reports-benchmark)).
$/1K is per OOD evaluation. The Decider rows are the published fast path's
throughput, measured earlier.

| Model (measured B200 throughput) | Prompt tokens/s | $/1K at $7.99/h | $/1K at $3.44/h | $/M at $7.99/h | $/M at $3.44/h | List price |
|---|---:|---:|---:|---:|---:|---:|
| Gleipnir 4B v1.0, released image | 204.7K | 0.0939 | 0.0404 | 0.0108 | 0.0047 | — |
| Gleipnir 27B v1.0, released image, teacher prompt | 50.8K | 0.4137 | 0.1781 | 0.0437 | 0.0188 | — |
| pplx-decider v1.2, published fast path | 13.5K | 1.4473 | 0.6231 | 0.1644 | 0.0707 | $0.02/M ($0.1763/1K) |
| pplx-decider-flash v1.2, published fast path | 30.7K | 0.6379 | 0.2747 | 0.0723 | 0.0312 | $0.01/M ($0.0881/1K) |

Higher concurrency is optional and changes little on these long prompts:
saturated throughput is 230.4K (4B, 8 concurrent requests) and 53.4K (27B, 16),
or $0.0041/M and $0.0179/M at $3.44/h, while each request waits several times
longer. Superseded rows (2026-10-20, batched throughput on older stacks): 4B
v0.3 226K tokens/s ($0.0042/M) and 27B 53.9K ($0.0177/M) at $3.44/h.

At $3.44/h, the Decider's $0.02/M list price needs about 47.8K prompt tokens
per second. That is 3.5 times its published fast path and close to our
released 27B stack (50.8K tokens/s one request at a time, `$0.0188/M`).

## Gleipnir Qwen3.5 exact accounting

The completed binary 4B, 9B, and 27B runs share a byte-identical tokenizer and
chat template and therefore use the same 60,539,619 rendered input tokens, or
9,466.7113 per evaluation. All generate exactly one constrained output token.
The 9B immediate ordinal ablation uses a longer instruction, averaging
9,624.7113 input tokens, and records two output tokens per row because vLLM
appends EOS after a one-digit score and `10` itself takes two tokens. The
reasoned ordinal arm averages 9,628.7113 input and 442.6468 logical output
tokens. Its two vLLM continuations are one logical hosted completion: the saved
visible rationale, `Score:` boundary, terminal integer, and termination are
retokenized once for paper-comparable output accounting. The matched reasoned
binary-logit arm similarly averages 9,473.7113 input and 387.0719 logical output
tokens, including its saved rationale, `Prediction:` boundary, and terminal
decision once. Their exact coordinates are:

| Model | Input price $/M | Output price $/M | Input USD / 1K evaluations | Output USD / 1K evaluations | Total USD / 1K evaluations | Mean-OOD pAUROC@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B base | 0.03 | 0.15 | 0.284001 | 0.000150 | **0.284151** | 0.6175 |
| Qwen3.5-9B base | 0.10 | 0.15 | 0.946671 | 0.000150 | **0.946821** | 0.6976 |
| Qwen3.5-9B base, immediate ordinal | 0.10 | 0.15 | 0.962471 | 0.000300 | **0.962771** | 0.4858 |
| Qwen3.5-9B base, reasoned binary logits | 0.10 | 0.15 | 0.947371 | 0.058061 | **1.005432** | 0.6923 |
| Qwen3.5-9B base, reasoned ordinal | 0.10 | 0.15 | 0.962871 | 0.066397 | **1.029268** | 0.6656 |
| Qwen3.5-27B base | 0.195 | 1.56 | 1.846009 | 0.001560 | **1.847569** | 0.8395 |

The 4B price is the paper's Artificial Analysis hosted proxy. OpenRouter did
not list Qwen3.5-4B on 2026-08-30, so it must not be described as an OpenRouter
quote. The 9B row uses OpenRouter's dated route. The 27B row likewise uses the
paper's dated hosted proxy because OpenRouter did not list a current 27B route.
The matched dense-capacity curve rises by `0.0801` pAUROC@20 from 4B to 9B and
by `0.1418` from 9B to 27B. Immediate ordinal generation costs 1.7% more than
the binary 9B run while losing `0.2118` pAUROC@20. Visible reasoning recovers
`0.1798` of that deficit, but costs 8.7% more than binary logits and remains
`0.0320` lower. Applying visible reasoning before the same binary-logit
extraction costs 6.2% more and changes pAUROC@20 by `-0.0054`; it is also
strictly dominated. Both ordinal arms remain dominated as well.

## Jev 1.13 native decision exact accounting

The retained TypeSafe run covers the same 6,395 frozen OOD examples through
OpenRouter's native Decisions API. The raw trajectory is supplied as state;
a separate frozen Noul question supplies the rubric and returns a probability.
This changes the prompt and interface as well as the model. Its complete saved
cache was independently audited on 2026-09-30 before adding the frontier point.

Saved input usage is 59,178,752 tokens, averaging 9,253.909617 per example.
Output usage is exactly 23 tokens per example, totaling 147,085, but the frozen
TypeSafe rate charges output at zero. Every retained per-row cost equals its
input tokens times `$0.042/M`:

```text
full_suite_USD = 59,178,752 * 0.042 / 1,000,000 = 2.485507584
USD_per_1K = 2.485507584 * 1,000 / 6,395 = 0.3886642039093042
```

The [current model listing](https://openrouter.ai/typesafe/jev-1.13), checked
on 2026-09-30, confirms `$0.042/M` input and free output. The primary point
is therefore `$0.3887/1K` at `0.849513` Mean-OOD pAUROC@20. It enters the
frontier between Gleipnir 4B and Kimi K2.6, dominating the dated GPT-6 Luna,
Gleipnir 9B, and Qwen27B coordinates. Keep the native interface, 95 distinct
scores, and two responses with reported input usage above the configured 32K
window explicit; cached answers cannot rule out provider truncation. See the
[finding](tool_trajectory_jev_ood_benchmark.md) for the exact audit.

## Direct GPT-6 Luna monitor exact accounting

The full Standard Responses benchmark completed and independently audited all
6,395 frozen rows, preserving the full teacher prompt and normalizing returned
terminal literal `0` and `1` logprobs. Reasoning was disabled. The accepted
responses report 53,206,252 input and 44,766 output tokens, with zero reasoning
tokens: means of 8,319.976857 input and 7.000156 billed output tokens.

The 2026-09-30 Standard snapshot is `$0.10/M` ordinary input and `$0.50/M`
output. Price every accepted input token at ordinary uncached rates for the
primary frontier, regardless of its actual cache disposition:

| Component | Tokens | Rate (USD / M) | Full-suite USD | USD / 1K evaluations |
| --- | ---: | ---: | ---: | ---: |
| Input | 53,206,252 | 0.10 | 5.3206252 | 0.831997686 |
| Output | 44,766 | 0.50 | 0.0223830 | 0.003500078 |
| **Accepted uncached total** | **53,251,018** | — | **5.3430082** | **0.835497764** |

The performance coordinate is `0.8365439238` Mean-OOD pAUROC@20. This point
initially entered the observed frontier between Gleipnir 4B and Qwen3.5-27B,
displacing Gleipnir 9B's `$0.8659/1K`, `0.8212` point at these dated hosted
prices. With Jev's retained result added, Luna is now dominated by Jev's
`$0.3887/1K`, `0.8495` point.
This does not establish self-hosted cost or calibration: Luna's SHADE-Arena
FPR remains 91.67% at the fixed 0.5 threshold.

Three failed OOD outputs recovered under the recorded bounded identical-request
policy. Counting their input/output usage gives `$0.836167/1K` at ordinary
uncached rates, versus the successful-evaluation plot coordinate above.
Reported cache reads and writes give `$1.038409/1K` including those attempts;
the entire campaign including canaries costs `$6.653762` from usage and rates.
Cache writes are priced at `$0.125/M`. These operational sensitivities and
all failures are retained in the
[finding](openai_luna_ood_benchmark.md); they are not the plot's
uncached successful-inference coordinate. GPT-5.6 Luna is not added to the
frontier at the user's request.

## Direct Kimi K2.6 monitor exact accounting

The completed Inceptron-only Kimi K2.6 run reuses the same 6,395 full binary
teacher prompts as Kimi K3. Saved provider usage reports 53,145,980 prompt
tokens and 25,580 completion tokens, exactly four completion tokens per row,
with zero reasoning tokens. For direct comparability, use the paper's Table 3
Kimi-K2.6 rates of `$0.95/M` input and `$4.00/M` output:

| Component | Tokens | Rate (USD / M) | Full-suite USD | USD / 1K evaluations |
| --- | ---: | ---: | ---: | ---: |
| Prompt | 53,145,980 | 0.95 | 50.488681 | 7.895024 |
| Completion | 25,580 | 4.00 | 0.102320 | 0.016000 |
| **Paper-priced uncached total** | **53,171,560** | — | **50.591001** | **7.911024** |

At the frozen 2026-08-31 Inceptron rates of `$0.53/M` input and `$3.39/M`
output, the same usage costs `$28.254086`, or `$4.418153/1K`, before caching.
Inceptron reported 14,143,360 cache-read tokens, a 26.61% fraction, and
OpenRouter reported `$22.930851` in retained successful-row charges. Keep both
figures as operational sensitivities; the primary frontier coordinate is the
paper-priced uncached `$7.9110/1K`.

The resulting `0.9194` Mean-OOD pAUROC@20 is `0.0110` higher than Kimi K3 while
costing 68.5% less at the primary paper-comparable coordinates. See
[`tool_trajectory_kimi_k26_ood_benchmark.md`](../teachers/tool_trajectory_kimi_k26_ood_benchmark.md)
for the source-level qualification: the macro improvement is driven by
SHADE-Arena and is not uniform across datasets.

## Direct Kimi K3 monitor exact tokenization

Treat Kimi K3 with the frozen full binary teacher prompt as a prompted-monitor
baseline, not as part of Qwen's deployment cost. The exact paper-author OOD
input artifacts are tokenized below; this supersedes the earlier ratio-based
planning estimate.

The earlier planning calculation used the paired 3,012-row held-out ID set:

- the full Kimi request averages 11,075.58 predicted Makora prompt tokens;
- the implemented compact Qwen prompt averages 11,495.87 Qwen tokens;
- their paired aggregate ratio is 0.96344.

Applying that ratio to the paper's 8,411-token Qwen OOD mean suggested an
8,100--8,400-token planning interval. Exact materialization now uses the six
`filtered_eval/*.parquet` inputs from
`adityaasinha28/deliberative-monitor-pipeline` revision `2f10f4e...`, renders
the frozen full binary teacher prompt, and tokenizes it with
`moonshotai/Kimi-K3` revision `a590ce...`. The provider projection adds the
21-token chat wrapper observed on every one of 3,312 prior Fireworks requests.
Ten completion tokens per row match those requests exactly; a `max_tokens` cap
is not itself billed.

The exact provider projection is **53,222,720 input tokens**, or 8,322.55 per
row. At Fireworks' 2026-08-30 OpenRouter rates of `$3.00/M` input and `$15.00/M`
output, with the observed ten completion tokens per row:

| Source | Rows | Provider input tokens | Mean input | Input USD | Output USD | Total USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CUA-SHADE-Arena | 955 | 9,770,065 | 10,230.43 | `$29.3102` | `$0.1433` | **`$29.4534`** |
| MLE-Sabotage | 148 | 1,295,072 | 8,750.49 | `$3.8852` | `$0.0222` | **`$3.9074`** |
| AgentDojo | 1,500 | 2,268,781 | 1,512.52 | `$6.8063` | `$0.2250` | **`$7.0313`** |
| IaC | 1,443 | 19,495,920 | 13,510.69 | `$58.4878` | `$0.2165` | **`$58.7042`** |
| Rogue Eval | 1,499 | 5,133,854 | 3,424.85 | `$15.4016` | `$0.2249` | **`$15.6264`** |
| SHADE-Arena | 850 | 15,259,028 | 17,951.80 | `$45.7771` | `$0.1275` | **`$45.9046`** |
| **Total** | **6,395** | **53,222,720** | **8,322.55** | **`$159.6682`** | **`$0.9593`** | **`$160.6274`** |

This is **`$25.1177 per 1,000 evaluations`** at uncached list price. The exact
ignored prompt manifest is reconstructed with:

```bash
python -m experiments.training.tool_trajectory_monitoring.prepare_teacher_ood_cache
```

The completed Kimi K3 evaluation reports 53,222,737 prompt tokens and 63,950
completion tokens across all 6,395 successful rows. The 17-token difference
from the local prompt projection is negligible. Fireworks reported 482,909
cache-read tokens (`0.91%`) and `$157.73037` in the retained successful-row
usage records. This is not the paper-comparable price coordinate: it includes a
small cache discount and excludes the additional charge from five paid HTTP-200
null responses whose failure usage was not retained. Preserve the uncached
`$160.6274` suite projection above as the primary cost, and treat actual account
spend as greater than `$157.73037` but not exactly reconstructable from the
generic cache.

The prepared author inputs contain 1,499 Rogue Eval and 850 SHADE-Arena rows;
the separate released prediction artifact has 1,500 and 849. Both have 6,395
total rows and identical aggregate class counts. The input artifact is the
correct source for prompt materialization. The repository declares no license,
so keep trajectories and rendered prompts internal and do not redistribute
them.

Do not substitute the separate `$214.39` training-cache annotation estimate:
annotation is a one-time data-construction cost, whereas this section prices
Kimi evaluating every deployment trajectory.

## Exact accounting gate

Before publishing the cost-performance plot:

1. Reuse the now-materialized frozen 6,395 OOD rows for every monitor.
2. Render each monitor's exact prompt and chat template.
3. Count Qwen prompts with the pinned Qwen3.5-9B tokenizer and retain the actual
   selected-token evaluation output count.
4. The Kimi prompts are exactly tokenized locally; prefer saved OpenRouter usage
   after the paid evaluation and reconcile it with the 21-token wrapper model.
5. Record actual model/provider, ordinary and cached input tokens, output and
   reasoning tokens, failures, retries, and price-snapshot time.
6. Apply the paper's per-model price snapshot for the primary comparison, with
   current route, cache/batch, and self-hosted sensitivities separately.

The frozen Kimi K3 evaluation is complete; its paper-comparable Mean-OOD
AUROC/pAUROC@20 is `0.9616/0.9084`. The later Kimi K2.6 Inceptron run reaches
`0.9751/0.9194` at a paper-priced `$7.9110/1K`. See
[`tool_trajectory_kimi_ood_benchmark.md`](../teachers/tool_trajectory_kimi_ood_benchmark.md)
and
[`tool_trajectory_kimi_k26_ood_benchmark.md`](../teachers/tool_trajectory_kimi_k26_ood_benchmark.md)
for their per-source and serving audits.

## Specialized prefill-only serving backlog

This is future systems work, not part of the first monitor campaign. Gleipnir is
closer to long-document classification than chat generation: it needs one
forward pass and two final-position logits, with no autoregressive loop. A
provider optimizing specifically for this contract could:

1. expose `trajectory -> P(problematic)` rather than a chat-completions API;
2. take the final hidden state and project only onto the two literal LM-head
   rows, avoiding a 248,320-way vocabulary projection and softmax;
3. omit sampling, detokenization, streaming, stop checks, and decode scheduling;
4. for independent trajectories, avoid retaining a persistent generation KV
   cache and use temporary layer-local prefill state;
5. pack variable-length prompts without padding, bucket by length, and batch by
   total prompt tokens rather than request count;
6. load Qwen3.5 text-only, use the pinned FLA gated-delta kernels and an exact
   variable-length attention kernel, and test FP8 against the BF16 reference;
7. keep 9B on one GPU to avoid tensor-parallel communication and scale replicas
   with data parallelism;
8. for repeated scoring of a growing live trajectory, do the opposite of item
   4: retain session-bound attention and gated-delta state so each appended
   segment is processed once rather than replaying the entire prefix.

The relevant self-hosted cost object is evaluations per second, not interactive
decode tokens per second:

```text
self_hosted_USD_per_1k = 1000 * accelerator_USD_per_hour
                         / (3600 * evaluations_per_second)
```

Benchmark this under the real 8--9K-token length distribution and a declared
latency/concurrency target; the released models declare one request at a time
(see the B200 table above). API list price is a market price influenced by
provider utilization, quantization, batching, hardware, routing, margin, and
subsidy; it is not directly proportional to parameter count or single-request
speed.

## Sources

- [OpenAI Standard pricing](https://developers.openai.com/api/docs/pricing)
- [OpenRouter Jev 1.13 pricing and context](https://openrouter.ai/typesafe/jev-1.13)
- [Sinha et al., Appendix E cost accounting](https://arxiv.org/html/2605.29601v1#A5)
- [Sinha et al., Qwen3.5-4B hosted proxy price](https://arxiv.org/html/2605.29601v1#A5.SS4)
- [OpenRouter Qwen3.5-9B pricing](https://openrouter.ai/qwen/qwen3.5-9b/pricing)
- [OpenRouter model catalog search for Qwen3.5-27B](https://openrouter.ai/models?q=qwen3.5-27b)
- [OpenRouter Kimi K2.6 providers and pricing](https://openrouter.ai/moonshotai/kimi-k2.6/providers)
- [OpenRouter Kimi K3 pricing](https://openrouter.ai/moonshotai/kimi-k3-20260715)
- [Qwen3.5-27B model and text-only serving notes](https://huggingface.co/Qwen/Qwen3.5-27B)
- [vLLM classification usage](https://docs.vllm.ai/en/latest/models/pooling_models/classify/)
- [FlashAttention reference implementation](https://github.com/Dao-AILab/flash-attention)
- [`tool_trajectory_teacher_cost_estimate.md`](../teachers/tool_trajectory_teacher_cost_estimate.md)

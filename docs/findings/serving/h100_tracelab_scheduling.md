# Admission scheduling for agent-monitor traffic on an H100

Status: completed.
Date: 2026-12-09.

Question: when one H100 serves the Gleipnir 4B to many agent sessions with
prefix caching on and one request at a time, does PrefillOnly's
cache-aware admission order (Du et al., arXiv 2505.07203, §6) lower latency
against vLLM's first-come-first-served order, and does an FP8 KV cache
extend how many sessions fit? Contracts, commands and per-session receipts:
[`prefill_scheduling`](../../../experiments/serving/prefill_scheduling/README.md).

## Setup

One Lambda `gpu_1x_h100_sxm5` (us-south-3), vLLM 0.31.0, the H100 fast stack
([finding](h100_serving_port.md)), Gleipnir 4B v0.4, `--max-num-seqs 1`,
align-mode prefix caching (528-token blocks), 1,048,576-token limit with
static YaRN. The 4B's prefix cache holds about 2.07M tokens.

- **Policies.** `fcfs` (stock vLLM); `calibrated` (PrefillOnly: fewest
  uncached tokens first, minus 500 tokens/s of waiting time); `srjf` (cost
  fixed at arrival, no aging).
- **Workload.** TraceLab's released coding-agent trace (4,265 Claude Code
  and Codex sessions; token counts and timestamps). Each agent round is one
  monitor request over the session's context so far (median 124,536 tokens),
  paced closed-loop by the recorded time between rounds. 4, 8, 16 and 32
  active sessions, 600 s per pass, seeds 0–2 drawing different windows,
  every policy replaying the same windows.

The paper's own workloads (`s01`) never evict from the cache and did not
meet the rule; the TraceLab replay was the deciding test.

## Result

Averaged over seeds, `calibrated` against `fcfs`:

| Sessions | Mean | P99 | P99.9 | Max | Completed requests | Hit rate (`fcfs` → `calibrated`) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | −0.4% | +0.1% | same | same | −0.3% | 0.972 → 0.972 |
| 8 | −13.6% | −4.6% | −1.8% | −1.7% | +1.0% | 0.844 → 0.858 |
| 16 | −59.5% | −29.0% | +15.8% | +25% | +5.2% | 0.728 → 0.835 |
| 32 | −93.5% | −58.4% | +61.7% | +82.7% | +351% | 0.005 → 0.753 |

At 32 sessions `calibrated` answered 628 requests with a mean of 9.0 s;
`fcfs` answered 139 with a mean of 138 s. The selection rule (mean −10% at
some level, P99 no more than +10% and completions no more than −5% at every
level) is met. One 4-session pass was overlapped for 30 s by a second
driver started by mistake; it was rerun alone, and the user ruled
(2026-12-10) that the rerun stands (the overlapped pass alone would raise
that level's P99 63.5%). `calibrated` lowers P99 at every level with a
queue; only P99.9 and the maximum rise. `srjf` matched `calibrated` within
noise.

- **The cache cliff.** Latency collapses once the sessions' live contexts
  outgrow the cache, at about 16 sessions of typical 100–150K-token
  contexts. A single near-1M-token session fills half the cache and moves
  the cliff down to 8 sessions (seed 1).
- **Why order matters past the cliff.** Under `fcfs`, sessions take turns
  over a working set larger than the cache and LRU evicts each context just
  before its next turn, so every request recomputes its whole context (hit
  rate 0.5% at 32 sessions, about 33K tokens/s). Serving the cached sessions
  first keeps a subset warm.
- **The cost is the extreme tail.** Evicted sessions wait while cached ones
  go ahead: P99.9 and the maximum rise (396 s against 217 s at 32 sessions)
  while P99 and the count over 60 s fall. The 500 tokens/s aging term is too
  small to bound this; the user kept it unchanged.

## FP8 KV cache

An FP8 KV cache (`--kv-cache-dtype fp8`, FA3 attention in FP8) holds
4,117,681 tokens on the 4B against 2,065,041 with BF16; the align-mode Gated
DeltaNet snapshots did not limit the gain. With `calibrated`, averaged over
seeds:

| Sessions | Mean BF16 → FP8 | Max | Requests | Hit rate |
|---:|---:|---:|---:|---:|
| 16 | 10.0 → 2.3 s (−77%) | 102 → 56 s | 561 → 597 | 0.835 → 0.951 |
| 32 | 9.0 → 14.3 s (+59%) | 396 → 251 s | 628 → 555 | 0.753 → 0.876 |

The frozen test (32 sessions: mean −25% and more requests) fails: the cliff
does not move. FP8 attention computes uncached tokens about 30% slower at
these 100K–1M-token contexts (about 19–25K tokens/s against 30–33K while
busy; the 2026-12-08 port measured +7% above 16K tokens). Up to the point
where the working set fits in 4.1M tokens the doubled cache wins by far; past
it, the slower recompute dominates. The tail improves at both levels. The
user decides whether the 4B adopts FP8 KV.

## Consequences

- `calibrated` goes into the next serving image as an option for one-request-at-a-time monitoring with
  prefix caching ([image plan](../../plans/yarn_default_context.md), item 2).
- Scheduling only reorders what the cache can hold. Beyond the cliff, the
  remaining lever is a larger cache. FP8 KV doubles it but slows long-context
  attention. vLLM 0.31's native KV offloading to host memory
  (`--kv-offloading-size`, which supports align-mode Mamba state; the H100
  host has 221 GB of RAM) would keep BF16 attention. Offloading was not
  tested, nor how `calibrated` would count offloaded blocks.
- The 27B on H100 serves with FP8 KV, since BF16 cannot hold a 1M-token
  request: its ID check passed (pAUROC@20 0.9424
  vs 0.9420 BF16) and the cache grows from 621,863 to 1,165,994 tokens with
  YaRN ([H100 record](../../../experiments/serving/h100_serving/README.md#run-log)).

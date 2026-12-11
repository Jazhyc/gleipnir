# Admission scheduling for agent-monitor traffic on an H100

Status: completed.
Date: 2026-12-09.

Question: when one H100 serves the Gleipnir 4B to many agent sessions with
prefix caching on and one request at a time, does PrefillOnly's
cache-aware admission order (Du et al., arXiv 2505.07203, §6) lower latency
against vLLM's first-come-first-served order, and do an FP8 KV cache or a
host-memory KV tier extend how many sessions fit? Contracts, commands and per-session receipts:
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
it, the slower recompute dominates. The tail improves at both levels. FA3's source (the commit vLLM 0.31
builds, `9cd61de3`) records FP8 prefill at about 0.54x BF16 at head
dimension 256, from its two-level FP8 accumulation; our FP8 pages (1,056
tokens for the 4B, 1,568 for the 27B) are not multiples of its 128-token
tile, so it also loads KV without TMA and without intra-warpgroup overlap
(source reading, not profiled; the user set it aside, 2026-12-10). The
user ruled out FP8 KV for the 4B (2026-12-10); the 27B keeps it, since BF16
cannot hold a 1M-token request.

## Host-memory KV tier

vLLM 0.31's native offloading connector with 150 GiB of host memory (about
4.9M tokens behind the 2.07M on the GPU, BF16 attention kept; Gated DeltaNet
state only at request boundaries), with `calibrated` pricing host-tier tokens
at 0.05 of a recomputed one. Averaged over seeds, against `calibrated`
without the tier:

| Sessions | Mean | Max | Requests | GPU / host hit rate |
|---:|---:|---:|---:|---:|
| 8 | 8.8 → 0.22 s (−97%) | 54 → 6 s | 172 → 210 | 0.858 → 0.920 / 0.052 |
| 16 | 10.0 → 0.33 s (−97%) | 102 → 7 s | 561 → 619 | 0.835 → 0.894 / 0.076 |
| 32 | 9.0 → 8.8 s (−3%) | 396 → 106 s | 628 → 700 | 0.753 → 0.612 / 0.290 |

The frozen test (32 sessions: mean −25% and more requests) fails. Up to 16
sessions the tier removes the cliff: the near-1M-token sessions that starved
before reload their context instead of recomputing it, and every request
finishes within 8 s. At 32 sessions more requests complete and the worst
wait falls from 396 s to 106 s, but the mean holds; on one seed of three
fewer requests complete, as reloads displace other sessions' blocks from the
GPU cache. The tier redistributes latency at 32 sessions rather than removing
it: P90 rises from 18 to 31 s while P99 falls from 90 to 74 s and P99.9 from
350 to 101 s. Copies ran at 54.7 GB/s and took at most 19 s of a 600 s pass.
These runs kept the tier in `/dev/shm`, which must be large enough (Docker
defaults to 64 MB); the image now maps it from anonymous memory instead
([plan](../../plans/yarn_default_context.md), item 2). Despite the failed rule, the user adopted the tier for the image
(2026-12-10) for its bounded worst case and its gains up to 16 sessions.

**Why 32 sessions still recompute (analysis of the `s05` records).** The tier
is write-through: every computed chunk is copied to the host as it is
prefilled, and the GPU cache drops blocks without copying them, so the host
holds a superset of the GPU's contents and the two tiers together hold about
4.9M distinct tokens, not 7M. At 32 sessions the sessions' live contexts
peak at 5.0, 6.9 and 5.0M tokens (seeds 0–2), beyond the tier, against
2.4–4.2M at 16 sessions. Passes at 32 sessions recompute 12.1, 10.6 and
5.4M tokens; the new content they bring (each session's first context,
compactions and per-turn growth, an upper bound on what must be computed)
is 8.8, 8.3 and 7.1M, so on seeds 0 and 1 at least 3.3M and 2.3M tokens
(about 100 and 70 s of prefill at 33K tokens/s) were computed earlier and
lost from both tiers. A host tier of about 7M tokens (230 GB) would have
held every live context in these passes. `s06` reran 32 sessions with the
largest tier `auto` gives on this 221 GB host (186 GiB, about 6.1M tokens):
seed 2 (peak 5.0M) answers every request within 7 s (mean 1.2 → 0.4 s), seed
0 (peak 5.8M) completes 45% more requests at a third of the mean (8.5 → 3.2
s), but seed 1 (peak 6.9M, near-1M-token sessions) loses (16.6 → 26.1 s,
499 → 400 requests): it recomputes less, yet its GPU hits fall from 29.8M to
16.0M tokens as reloads displace GPU blocks. Averaged over seeds the mean
rises 13% with 16% more requests, so the frozen test (mean −10%) is not met;
past a working set the tier mostly holds, how reloads compete for the GPU
cache, not the tier's size, limits the worst seed
([run log](../../../experiments/serving/prefill_scheduling/README.md#run-log)).

## Reload-aware scheduling

With the 186 GiB tier, `calibrated` still lost on the seed whose near-1M-token
sessions overflow both tiers: host reloads evicted the GPU blocks of sessions
that were waiting their turn. Three variants were tested against it at 32
sessions on driver 580 (`s07`, 2026-12-11; frozen rule: mean −10% or better,
requests not below −2%, P99 not above +10%, seed means):

| Arm | Requests | Mean | P99 | Rule |
| --- | ---: | ---: | ---: | --- |
| `calibrated` | 807 | 10.41 s | 62.2 s | control |
| `protect`: before each admission, move the waiting requests' cached blocks out of eviction's way | +5.6% | −42.1% | +2.7% | met |
| `displace`: add the waiting requests' cached work an admission would evict to its cost | +4.4% | −25.6% | +25.9% | not met |
| both | +5.9% | −41.1% | +7.9% | met |

The rule took `protect`, the simpler of the two within 3%. The gain is all on
seed 1, where protection raised the GPU hit rate from 0.29 to 0.43 and halved
the mean; on seed 0 it cost 18% of mean latency, and seed 2 never lost a
context. At 8 and 16 sessions (`s08`) nothing was ever under threat, so
`protect` made `calibrated`'s decisions (mean within 0.4%). Without the host
tier at 32 sessions (`s09`), it cut the mean 13% and P99 23% and completed
5.4% more requests; the worst waits did not improve.

## Consequences

- **Open: reload displacement.** On `s06` seed 1, the two sessions of
  777–967K tokens get 7 requests (2, starved at 604 s, without the tier), and
  each reload fills about 45% of the GPU cache; the other 34 sessions fall
  from 618 requests at 8.9 s (`s03`) to 493 at 15.7 s (`s05`) and 393 at
  24.9 s (`s06`). Throughput drops from 119K to 102K prompt tokens/s although
  the copies account for about 22 s of the 600 s pass. `calibrated` does not
  price the blocks an admission evicts; the user wants a better scheduler
  before image 1.3 ([plan](../../plans/yarn_default_context.md), item 2).

- `calibrated` goes into the next serving image as the default whenever
  prefix caching is on ([image plan](../../plans/yarn_default_context.md),
  item 2), replaced for 1.3 by `protect` (same order, plus protection of the
  waiting sessions' cached blocks; [above](#reload-aware-scheduling)), with the host-memory KV tier and its host-aware cost as an option
  for both models (`--kv-offload-gib auto`: available memory minus 30 GiB;
  the 27B's gain is unmeasured).
- Scheduling only reorders what the cache can hold. Beyond the cliff, the
  remaining lever is a larger cache. FP8 KV doubles it but slows long-context
  attention; a host-memory tier keeps BF16 attention and removes the cliff
  through 16 sessions, but neither moves it at 32.
- The 27B on H100 serves with FP8 KV, since BF16 cannot hold a 1M-token
  request: its ID check passed (pAUROC@20 0.9424
  vs 0.9420 BF16) and the cache grows from 621,863 to 1,165,994 tokens with
  YaRN ([H100 record](../../../experiments/serving/h100_serving/README.md#run-log)).

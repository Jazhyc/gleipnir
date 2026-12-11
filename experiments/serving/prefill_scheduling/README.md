# Prefill-only admission scheduling on an H100

Question: when one GPU serves many users with prefix caching on and runs one
request at a time, does PrefillOnly's admission scheduler (Du et al.,
[arXiv 2505.07203](https://arxiv.org/abs/2505.07203), §6) lower latency
against vLLM's first-come-first-served order? If it does, it goes into the
serving image as an option.

User scope (2026-12-09): an enterprise deployment where the GPU keeps a prefix
cache for several users. No batching, because a few percent more throughput
is not worth slower decisions. The study takes the paper's workloads and runs
on a Lambda H100. The KV-memory parts of PrefillOnly are out of scope (its
suffix discard drops what an agent session's next request would reuse).

## Contract (frozen 2026-12-09, before any run)

**Hypothesis.** With requests served one at a time, ordering admissions by
uncached prompt tokens, recomputed before each admission and aged by time
waited, lowers mean latency at the same arrival rate without raising P99
latency, and the gain comes partly from prefix-cache awareness (beyond plain
shortest-job-first).

**Server.** The H100 fast stack of [`h100_serving`](../h100_serving/)
(FP8 projections, lean GDN, Gigatoken, graphs, 32,768-token chunks) with
align-mode prefix caching (`--enable-prefix-caching --mamba-cache-mode align`),
`--max-num-seqs 1` and a 65,536-token context. Each pass starts from an empty
prefix cache (`POST /reset_prefix_cache`).

**Policies** (`gleipnir.serving.prefill_scheduler`):

| Policy | Order of the waiting queue before each admission |
|---|---|
| `fcfs` | arrival order: stock vLLM, no custom scheduler (baseline) |
| `srjf` | uncached prompt tokens when the request was first seen, never updated (the paper's naive SRJF) |
| `calibrated` | uncached prompt tokens now − λ × seconds waited, λ = 500 tokens/s (the paper's default) |

**Workloads** ([`workload.py`](workload.py), the paper's §7.1):

- *Post recommendation*: 20 users, profiles drawn from N(14,000, 3,000) tokens
  (minimum 1,000), 50 requests per user, each the profile plus one 150-token
  post (1,000 requests).
- *Credit verification*: 60 users, one request each, histories of
  40,000–60,000 tokens (uniform).

Texts are random single-token words (a template, unstated in the paper, adds
22–28 tokens), so section lengths are exact. Requests arrive as a Poisson
process over one shuffled order of all requests per seed; every rate and
policy replays the same order and the same arrival gaps, scaled by rate.

**Rates.** x is the request rate of the calibrated policy when the whole
workload arrives at once (the paper's definition), measured once per model
and workload at the start. Passes run at 0.25, 0.5, 1, 2, 3 and 4 x, arrival
seeds 0 and 1. Latency is from a request's scheduled arrival to its response,
so it includes queueing, tokenization and HTTP.

**Reported per pass.** Mean, P50, P99 and maximum latency, makespan, request
and prompt-token throughput, and the prefix-cache hit rate from vLLM's
counters. The calibrated and SRJF servers record how long ordering took.

**Models.** The 4B, both seeds. The contract first planned a 27B confirmation
(seed 0) if the 4B passed; the user decided on 2026-12-09, before results,
to test the 4B only. Rates are fractions of each model's own throughput, so
relative gains should carry over, apart from fixed per-request overheads and
cache block sizes that differ between the models.

**Selection rule.** Adopt `calibrated` as the image's scheduling option if, on
the 4B, averaged over seeds:

1. at some rate of 0.25–1 x it lowers mean latency against `fcfs` by at
   least 10% on both workloads, and
2. at no rate of 0.25–1 x does it raise P99 latency against `fcfs` by more
   than 10% on either workload.

Rates above x overload the server and are reported, not selected on. `srjf`
is a diagnostic: it separates cache awareness from shortest-job-first.

**Stop condition.** If `calibrated` is within 5% of `fcfs` in mean latency at
every rate of 0.25–1 x on both workloads, stop: no scheduler goes into the
image.

**Quality.** Not measured. Admission order changes which tokens hit the
cache, and cached scores drift from uncached ones as the
[prefix-caching decision](../../../docs/decisions/serving/prefix_cached_serving.md)
records, but the scheduler changes no kernel or precision. Every response is
still checked for two finite logits and the exact prompt token count.

## Mixed workload contract (frozen 2026-12-09, before its runs)

The paper's workloads turned out to say little about the deployment case
(user discussion, 2026-12-09, after the first calibrated passes and before any
FCFS pass): the post-recommendation profiles fill only about an eighth of the
4B's 1.98M-token prefix cache, so nothing is evicted (hit rate 0.939, the
maximum, at every rate); the two workloads never share a queue, so short
requests never wait behind long ones; and 0.25–0.5 x barely queues. The
paper-workload sweep (`s01`) finishes as a replication. The mixed workload
(`s02`) decides adoption.

**Workload** (`agent_sessions` in [`workload.py`](workload.py)): 100 agent
sessions, each an opening context (lognormal, median 8,000 tokens, σ 0.5,
2,000–40,000) followed by 5–15 steps (lognormal increments, median 600
tokens, σ 1.0, 50–8,000; sessions stop before 60,000 tokens), every step
being one request for the whole session so far; plus 100 one-off reviews of
20,000–60,000 tokens (uniform). 1,115 requests: 100 session openings, 915
steps, 100 reviews. Sessions reach 2.0M tokens in all, about the whole prefix
cache, and the reviews push 3.9M more tokens through it, so entries are
evicted. Arrivals are one Poisson stream over a random interleaving of all
requests; a session's steps keep their order. Latency is also reported by
kind (`first`, `step`, `review`); `step` is per-action monitoring.

**Rates.** x as before (calibrated, everything at once), measured for this
workload. Passes at 0.5, 0.6, 0.7, 0.8, 0.9 and 1.0 x, seeds 0 and 1, all
three policies, the 4B only.

**Selection rule.** Adopt `calibrated` as the image's scheduling option if,
averaged over seeds:

1. at some rate of 0.5–0.9 x it lowers mean latency against `fcfs` by at
   least 10%, and
2. at no rate of 0.5–1.0 x does it raise P99 latency against `fcfs` by more
   than 10%.

`srjf` separates cache awareness from shortest-job-first; the per-kind
latencies show who gains and who waits.

**Stop condition.** If `calibrated` is within 5% of `fcfs` in mean latency at
every rate of 0.5–0.9 x, no scheduler goes into the image.

## TraceLab replay contract (frozen 2026-12-09, before its runs)

The mixed workload above was cancelled before it ran (user, 2026-12-09):
production agent contexts are far longer. Monitor traffic is instead
replayed from TraceLab's released coding-agent trace (4,265 Claude Code and
Codex sessions, 357,161 rounds; token counts and timestamps, no text;
CC BY 4.0, TraceLab, SyFI Lab, University of Washington,
https://tracelab.cs.washington.edu, arXiv 2606.30560; release `v0.0.1`,
SHA-256 `9d265eae…b4e6b`). See [`tracelab.py`](tracelab.py).

**Requests.** Each agent round is one monitor request over the round's input
and output. A session's requests extend one another; a shrinking context
(compaction) starts a fresh one. Per round, the trace's monitor context is a
median 124,536 tokens (P90 257,628; 9.8% over 262,144; none over 1M); a
round adds a median 621 tokens (P99 16,774).

**Pacing.** Closed loop, as a gating monitor: after each answer the session
waits the recorded time to the end of its next round (median 7.8 s between
agent steps, 153 s after a human message), capped at 300 s.

**Load.** A fixed number of active sessions: 4, 8, 16 and 32 (the 4B's
1.98M-token prefix cache holds about 16 median contexts). Each slot replays
a window from a round drawn uniformly over the trace, so contexts follow the
trace's mix, and takes another window when one ends. Each slot's opening
context is sent untimed before the clock starts. Passes last 600 s; requests
in flight at the deadline count. Seeds 0, 1 and 2 draw different windows;
every policy and level replays the same windows per seed. Latency is
reported overall and by kind (`step`; `first`, a window's cold opening;
`compaction`), with completed requests and the prefix-cache hit rate.

**Context limit.** 1,048,576 tokens with static YaRN if the
[YaRN rule](../h100_serving/README.md#yarn-by-default-contract-2026-12-09-before-running)
passes for the 4B, so no round is dropped; otherwise 262,144 tokens, where
windows stop before an over-limit round.

**Selection rule.** Adopt `calibrated` as the image's scheduling option if,
averaged over seeds:

1. at some level it lowers mean latency against `fcfs` by at least 10%;
2. at no level does it raise P99 latency by more than 10%; and
3. at no level does it complete more than 5% fewer requests.

**Stop condition.** If `calibrated` is within 5% of `fcfs` in mean latency at
every level, no scheduler goes into the image.

## FP8 KV cache arm (frozen 2026-12-09, before its runs)

In the TraceLab replay, latency collapses once the sessions' live contexts
outgrow the prefix cache (about 16 sessions for the 4B). An FP8 KV cache
(`--kv-cache-dtype fp8`, the H100 `fastkv` step: FA3 attention in FP8)
stores attention keys and values in half the memory; the Gated DeltaNet
state snapshots kept per block in align mode do not shrink, so the gain in
cached tokens is measured, not assumed. On 2026-12-08 the 4B `fastkv` step
scored 0.9325 ID pAUROC@20 against 0.9326 for `fast`
([finding](../../../docs/findings/serving/h100_serving_port.md)).

**Arm.** `calibrated` with an FP8 KV cache, the TraceLab replay at 16 and 32
sessions, seeds 0, 1 and 2, otherwise as above (session `s04`). It is
compared with `calibrated` in `s03`, which replays the same windows.

**Reported.** The server's KV cache size in tokens at start; per level,
averaged over seeds: completed requests, mean, P99, P99.9 and maximum
latency, requests over 60 s, and hit rate.

**Reading.** The FP8 cache moves the cliff if, at 32 sessions averaged over
seeds, it lowers mean latency by at least 25% and completes more requests,
without raising mean latency at 16 sessions by more than 10%. The result
informs whether the serving stack adopts an FP8 KV cache, which the user
decides; nothing changes in the image on this run alone.

## Host-memory offloading arm (frozen 2026-12-10, before its runs)

Past the cliff the 4B's 2.07M-token prefix cache cannot hold the sessions'
live contexts; an FP8 cache doubled it but slowed long-context attention
(`s04`). Here the GPU cache stays BF16 and a host-memory tier sits behind it.

**Technique.** vLLM 0.31's native `OffloadingConnector` with its single CPU
tier: each finished prompt block (528 tokens, every layer) is copied by the
copy engine into pinned host memory as it is computed (write-through); the
host tier evicts LRU. On admission, tokens missing from the GPU cache are
looked up in the host tier, and a hit is copied back asynchronously before
the request runs; a request waiting for its copy does not hold the running
slot. Gated DeltaNet state is kept only at request boundaries (vLLM 0.31's
default `prefix_cache_retention_interval` of 0), so the tier holds mostly
attention KV. It loads through
[`gleipnir.serving.offload_connector`](../../../src/gleipnir/serving/offload_connector.py),
which is vLLM's connector with one guard: vLLM 0.31.0 kills the engine on an
out-of-window partial-tail state store (vLLM issue 61970, resumed long
conversations), and the guard skips that store, as the unmerged fix does,
counting each skip. References: CachedAttention (Gao et al., USENIX ATC
2024, arXiv 2403.19708) for session KV in host memory; Marconi (arXiv
2411.19379) and HiState (arXiv 2610.41508) for recurrent state in hybrid
models.

**Arm.** 150 GiB of host memory (of the host's 221 GB), about 4.9M tokens
at the 4B's 32.9 KB per token; the server log's tier size is recorded.
`calibrated` only (the user dropped the `fcfs` arm before the runs,
2026-12-10, since `calibrated` is the adopted scheduler), with a host-aware
cost the user asked for before the runs: GPU hits cost nothing, tokens in
the host tier beyond them cost 0.05 of a recomputed token
(`GLEIPNIR_SCHEDULER_HOST_COST`; copying 32.9 KB per token at 25-50 GB/s is
about 20-50x cheaper than recomputing at about 33K tokens/s), the rest cost
one, minus 500 tokens/s of waiting as before. The lookup reads the host
tier's index without changing it. BF16 KV cache, the TraceLab replay at
8, 16 and 32 sessions, seeds 0, 1 and 2, otherwise as `s03` (session `s05`). Each pass starts with
both tiers empty. It is compared with `calibrated` in `s03`, which replays
the same windows.

**Reported.** The tier size; per level, averaged over seeds:
completed requests, mean, P99, P99.9 and maximum latency, requests over
60 s, the GPU hit rate and the host hit rate (offload-tier tokens over all
prompt tokens); skipped tail stores; how often the scheduler found host
tokens to price.

**Reading.** Offloading moves the cliff if, for `calibrated` at 32 sessions
averaged over seeds, mean latency falls by at least 25% against `s03` and
more requests complete, without raising mean latency at 8 or 16 sessions by
more than 10%. An engine crash fails the arm. Offloading and the host-aware
cost are tested together, so a gain is credited to both; adopting them in the image is the user's decision.

## Larger host tier at 32 sessions (frozen 2026-12-10, before its run)

**Question.** The `s05` records show the sessions' live contexts at 32
sessions peak at 5.0–6.9M tokens, beyond the 150 GiB tier's 4.9M, and that
at least 2.3–3.3M tokens per pass (seeds 0 and 1) were recomputed after being
lost from both tiers ([finding](../../../docs/findings/serving/h100_tracelab_scheduling.md)).
Does the largest tier the image would choose remove that recomputation?

**Arm.** As `s05` at 32 sessions only, seeds 0, 1 and 2, with the tier the
image's `--kv-offload-gib auto` picks on the host (available memory minus a
30 GiB reserve, the user's choice of 2026-12-10; `/dev/shm` remounted so it
does not cap the tier), on the image check's instance after its cases
(session `s06`).

**Reported.** As `s05`, plus tokens recomputed per pass against the `s05`
pass with the same seed, and the server's peak host memory.

**Reading.** Descriptive; the tier is already adopted. The larger tier helps
if, averaged over seeds, mean latency at 32 sessions falls by at least 10%
against `s05` and more requests complete. An engine crash or host memory
exhaustion fails the arm and is recorded against the 30 GiB reserve.

## Reload-aware scheduling (frozen 2026-12-11, before its runs)

**Question** (user, 2026-12-10/11; the scheduler the 1.3 image ships). `s06`
showed that `calibrated` prices only a request's own uncached work. Admitting
a session's request takes GPU blocks, and computing its new tokens takes host
chunks, so it can push out the cached context of sessions already waiting;
those sessions then reload what was evicted from the GPU, or recompute what
was evicted from both tiers. On seed 1 at 32 sessions, GPU hits fell from
29.8M to 16.0M tokens as the tier grew. Copies themselves are cheap (54.7
GB/s, at most 19 s of a 600 s pass in `s05`). Does a scheduler that protects
or prices the cache of waiting sessions lower latency?

**Prior work.** CachedAttention (Gao et al., USENIX ATC 2024, arXiv
2403.19708) uses the waiting queue to decide what stays cached and what is
prefetched; Strata (Xie et al., OSDI 2026, arXiv 2508.18572) schedules to hide
slow tier loads, which our copies are not; CacheWise (arXiv 2606.16824)
admits the request needing the fewest new GPU blocks; HAServe (arXiv
2605.08581) chooses admissions by simulating what each would reclaim. None
prices the waiting sessions' cache in an admission order for one-at-a-time
serving.

**Arms** (`gleipnir.serving.prefill_scheduler`, one request at a time, λ = 500
tokens/s and host-tier tokens at 0.05 of a recomputed token in every arm):

| Arm | Admission order | Cache retention |
|---|---|---|
| `calibrated` | as adopted: own uncached work − λ × seconds waited | vLLM's LRU in both tiers (control) |
| `protect` | as `calibrated` | before each admission, the cached prefix blocks of every waiting request are moved to the most-recently-used end of the GPU free queue and touched in the host tier, so eviction takes the blocks of sessions not waiting |
| `displace` | `calibrated`'s cost plus the waiting requests' cached work the admission would evict, read from both tiers' eviction orders: a waiting request's GPU block costs 0.05 per token if the host tier also holds it, else 1; its host chunk costs 1 per token if the GPU does not hold it | LRU, as the control |
| `displace_protect` | as `displace` | as `protect` |

The reload price stays 0.05: copying a 4B token (32.9 KB) at the measured
54.7 GB/s against recomputing it at about 33K tokens/s gives 0.02, which would
change few orderings, so the arms vary only what the study asks. An explicit
cap on waiting is not an arm: it trades sessions against each other rather
than saving work, and λ already bounds starvation.

**Setup.** As `s06`: the 4B on the H100 fast stack with the CUTLASS fix, BF16
KV cache, the image's `auto` host tier (about 186 GiB on a Lambda
`gpu_1x_h100_sxm5`), YaRN to 1,048,576 tokens, the TraceLab replay with
seeds 0, 1 and 2, 600 s passes, both tiers emptied before each pass. Session
`s07`: every arm at 32 sessions (the level where the tier left the problem).
Session `s08`: `calibrated` and the selected arm, if any, at 8 and 16
sessions.

**Reported.** As `s06` (requests, mean, P99, P99.9, maximum, requests over
60 s, GPU and host hit rates, tokens recomputed, per seed and averaged),
plus, from a per-admission scheduler record kept by every arm: GPU, host and
recomputed tokens, the predicted displacement of the admitted request (by
tier), tokens recomputed because a waiting session's context was evicted from
both tiers, copy wait, and the time spent ordering and protecting.

**Selection rule.** Against `calibrated` in the same session, averaged over
seeds, an arm qualifies if at 32 sessions:

1. mean latency falls by at least 10%;
2. completed requests do not fall by more than 2%; and
3. P99 latency rises by no more than 10%;

and in `s08` it raises mean latency at 8 and 16 sessions by no more than 10%.
Of the qualifying arms, the image takes the one with the lowest mean latency
at 32 sessions; within 3% of it, the simplest (`protect`, then `displace`,
then `displace_protect`). An engine crash fails an arm.

**Stop condition.** If no arm qualifies in `s07`, `s08` does not run and 1.3
ships `calibrated` as adopted. The 27B adopts the selected arm with a launch
and smoke check only, as it did the tier; the B200 stack's scheduling
validation is in the [plan](../../../docs/plans/yarn_default_context.md#validation-before-release).

## `protect` without the host tier (frozen 2026-12-11, before its run)

**Question** (user, 2026-12-11). The host tier is opt-in, so most
prefix-caching servers run without it, and `s07`/`s08` measured `protect`
only with it. Should `protect` be the image's prefix-caching default with or
without the tier, or only with it?

**Arm.** Session `s09`: `calibrated` and `protect` with no host tier, as
`s03` at 32 sessions (BF16 KV cache, YaRN to 1,048,576 tokens, the TraceLab
replay with seeds 0, 1 and 2, 600 s passes, prefix cache emptied before each
pass), on the `s07` instance. Runs only if `protect` is selected after `s08`.
Without the tier `protect` reorders only the GPU free queue.

**Reported.** As `s07`.

**Rule.** If `protect` meets `s07`'s three conditions against `calibrated`
here (mean −10% or better, requests not below −2%, P99 not above +10%,
seed means), it becomes the default whenever prefix caching is on.
Otherwise it is the default only with the host tier, and `calibrated` stays
the default without it. Lighter loads without the tier are not rerun.

## Running

Runs on a Lambda `gpu_1x_h100_sxm5` with a persistent filesystem, set up as
in [`h100_serving`](../h100_serving/) (see the
[Lambda notes](../../../docs/infrastructure/lambda_cloud.md) for
`GLEIPNIR_H100_FS` and the driver's CUDA compatibility package).
`calibrated` runs first, because it measures x:

```bash
experiments/serving/prefill_scheduling/driver.sh s01 "4b:calibrated 4b:srjf 4b:fcfs"
experiments/serving/prefill_scheduling/driver.sh s03 "4b:calibrated 4b:srjf 4b:fcfs" \
    --workloads tracelab --seeds 0 1 2 --max-model-len 1048576
experiments/serving/prefill_scheduling/driver.sh s04 "4b:calibrated" \
    --workloads tracelab --seeds 0 1 2 --concurrency 16 32 \
    --max-model-len 1048576 --kv-cache-dtype fp8
experiments/serving/prefill_scheduling/driver.sh s05 "4b:calibrated" \
    --workloads tracelab --seeds 0 1 2 --concurrency 8 16 32 \
    --max-model-len 1048576 --offload-gib 150
experiments/serving/prefill_scheduling/driver.sh s07 \
    "4b:calibrated 4b:protect 4b:displace 4b:displace_protect" \
    --workloads tracelab --seeds 0 1 2 --concurrency 32 \
    --max-model-len 1048576 --offload-gib 186
```

Custom schedulers also write `admissions.jsonl`, one line per admitted
request (GPU, host and recomputed tokens, tokens recomputed after an earlier
request had computed them, predicted displacement) and a `reset` line per
pass.

With `--kv-cache-dtype fp8` the result directory gains an `_fp8kv` suffix;
with `--offload-gib N` an `_offloadNg` suffix and an `offload.json` receipt
(skipped tail stores).

The trace is downloaded once to `data/tracelab/` and checked against its
hash.

Results go to `results/prefill_scheduling/<session>/<model>_<policy>/`
(`<workload>_seed<s>_x<f>.json` per pass, `summary.json`, `workloads.json`
with prompt hashes and token counts, `scheduler.json`), x to
`<model>_calibration.json`, server logs to
`logs/lambda/prefill_scheduling/<session>/`.

## Run log

**`s01`, paper workloads, 4B, 2026-12-09.** Lambda `gpu_1x_h100_sxm5`,
us-south-3 (driver 570.148.08 with `cuda-compat-13-0`), filesystem
`gleipnir-h100-south3`, runner code of `e8d5de6d` (unchanged through `70e8cc6b`). Every pass
passed its checks (scheduler receipts, fast-stack receipts, cache hits).
x = 20.31 req/s (post recommendation, 1,000 requests in 49 s) and 1.309 req/s
(credit verification). Post-recommendation hit rate 0.939 on every pass,
the most the workload allows: the 20 profiles (about 275K tokens) never leave
the 1.98M-token cache. Credit verification has no reuse (hit rate 0).

Mean / P99 latency in seconds, two seeds averaged, and `calibrated` against
`fcfs`:

| Workload | Rate | `calibrated` | `srjf` | `fcfs` | Mean | P99 |
|---|---:|---:|---:|---:|---:|---:|
| Posts | 0.25x | 0.058 / 0.29 | 0.058 / 0.29 | 0.059 / 0.32 | −1.5% | −10% |
| Posts | 0.5x | 0.090 / 0.88 | 0.094 / 1.14 | 0.104 / 1.04 | −13.5% | −16% |
| Posts | 1x | 0.586 / 9.47 | 0.561 / 10.15 | 0.715 / 3.36 | −18.0% | +182% |
| Posts | 2x | 10.51 / 40.5 | 9.53 / 38.5 | 11.19 / 18.1 | −6.1% | +124% |
| Posts | 4x | 16.92 / 42.5 | 15.44 / 39.8 | 17.58 / 30.0 | −3.8% | +42% |
| Credit | 0.25x | 0.913 / 2.48 | 0.913 / 2.49 | 0.920 / 2.27 | −0.7% | +9% |
| Credit | 0.5x | 1.134 / 3.87 | 1.133 / 3.87 | 1.166 / 2.68 | −2.8% | +45% |
| Credit | 1x | 2.739 / 14.6 | 2.720 / 20.6 | 2.963 / 6.15 | −7.5% | +137% |
| Credit | 2x | 10.11 / 32.7 | 10.03 / 42.2 | 11.41 / 23.1 | −11.4% | +42% |
| Credit | 4x | 15.53 / 40.3 | 15.47 / 42.8 | 17.32 / 34.3 | −10.3% | +17% |

(3x is in `summary.json`.) **Rule: not met.** The mean condition holds for
posts (−13.5% at 0.5x, −18% at 1x) but not for credit (best −7.5% in
0.25–1x), and P99 rises far past 10% at 1x on both. Shortest-first lowers the
mean a little and holds the longest requests back: at λ = 500 tokens/s a
14K-token uncached profile waits about 28 s before it outranks a fresh cache
hit. `calibrated` spent 24.8 s in queue ordering over the sweep (`srjf`
1.4 s), because it looks every waiting request up in the cache at each
admission. The paper workloads never evict, so they barely test cache
awareness; the TraceLab replay decides.

**`s03`, TraceLab replay, 4B, 2026-12-09.** Same instance and filesystem,
`--max-model-len 1048576` with static YaRN (the 4B passed the YaRN rule in
[`yarn02`](../h100_serving/README.md#run-log)), runner code of `8904d264`.
The 4B's prefix cache held 2,065,041 tokens (`calibrated`) and 2,067,673
(`srjf`, `fcfs`, `s03check`). Every pass ran to its deadline
with no failed request.

- **Overlap.** A second driver was started by mistake while `calibrated`
  ran its first timed pass (seed 0, 4 sessions) and shared the CPU with it
  for about 30 s before it was stopped; its partial results are kept in
  `results/prefill_scheduling/s03_duplicate_failed/`. That pass was rerun
  alone afterwards (session `s03check`), as decided when the overlap was
  found, before any `srjf` or `fcfs` result.
- **End-of-run checks.** `fcfs` failed the check that every pass hit the
  prefix cache: seed 1 at 32 sessions had no hits at all. The check exists to
  catch caching being off, so it now asks for one hit per workload
  (`05f5b723`); all 12 passes and `summary.json` were written. The
  `s03check` run failed the scheduler check: at 4 sessions the queue never
  held two waiting requests, so `calibrated` never reordered anything and
  behaved as `fcfs`.

Averaged over seeds 0–2 (completed requests; mean, P99, P99.9 and maximum
latency in seconds; requests over 60 s; hit rate), with the `s03check` rerun
in place of the overlapped pass:

| Sessions | Policy | Requests | Mean | P99 | P99.9 | Max | >60 s | Hit rate |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | `calibrated` | 124 | 0.15 | 1.2 | 2.7 | 2.9 | 0 | 0.972 |
| 4 | `srjf` | 124 | 0.15 | 1.2 | 2.7 | 2.9 | 0 | 0.972 |
| 4 | `fcfs` | 124 | 0.15 | 1.2 | 2.7 | 2.9 | 0 | 0.972 |
| 8 | `calibrated` | 172 | 8.84 | 49.0 | 53.3 | 53.6 | 6.7 | 0.858 |
| 8 | `srjf` | 172 | 8.83 | 49.0 | 53.3 | 53.7 | 6.7 | 0.858 |
| 8 | `fcfs` | 171 | 10.22 | 51.3 | 54.3 | 54.5 | 7.3 | 0.844 |
| 16 | `calibrated` | 561 | 10.03 | 53.8 | 94.8 | 102.5 | 13.7 | 0.835 |
| 16 | `srjf` | 561 | 9.46 | 49.4 | 103.1 | 111.7 | 13.0 | 0.836 |
| 16 | `fcfs` | 533 | 24.77 | 75.7 | 81.9 | 82.1 | 16.7 | 0.728 |
| 32 | `calibrated` | 628 | 9.02 | 89.7 | 350.4 | 396.2 | 20.3 | 0.753 |
| 32 | `srjf` | 628 | 8.79 | 102.7 | 350.7 | 418.2 | 20.0 | 0.754 |
| 32 | `fcfs` | 139 | 138.26 | 215.5 | 216.7 | 216.9 | 120.7 | 0.005 |

`calibrated` against `fcfs`: mean −0.4%, −13.6%, −59.5% and −93.5% at 4, 8,
16 and 32 sessions; P99 +0.1%, −4.6%, −29.0% and −58.4%; completed requests
−0.3%, +1.0%, +5.2% and +351%. **Rule: met** with the rerun. With the
overlapped pass instead (mean 0.225 s, P99 4.06 s against 0.165 s and
1.08 s for both other policies on the same windows) the 4-session P99 rises
63.5% and condition 2 fails. User decision (2026-12-10): the overlap was
an operator error, not part of the protocol, so the rerun stands and
`calibrated` is adopted as the image's scheduling option.

- **Where it matters.** Latency collapses once the sessions' live contexts
  outgrow the cache: seed 0 had 2.09M tokens live at the end of its
  16-session pass and 5.70M at 32. Seed 1 drew two sessions near 1M tokens
  (about 785K and 967K) that fill most of the cache on their own, so it
  collapses from 8 sessions on, for every policy.
- **`fcfs` thrashes.** Sessions take turns over a working set larger than
  the cache, and LRU evicts each context just before its next turn: at 32
  sessions `fcfs` hit the cache on 0.5% of tokens and recomputed every
  context at about 33K tokens/s. Ordering by uncached tokens serves the
  sessions still cached first and keeps a subset warm (hit rate 0.75).
- **The cost is the extreme tail.** Evicted sessions wait while cached ones
  go ahead: at 32 sessions the slowest request waited 396 s under
  `calibrated` against 217 s under `fcfs`, and P99.9 is 350 s against
  217 s, while P99 and the count over 60 s are far lower. The aging term
  (λ = 500 tokens/s) is too small to bound this; the user kept it as is
  (2026-12-09).
- **`srjf` matches `calibrated`** within noise everywhere: the cache test,
  not the aging, does the work.

**`s04`, FP8 KV cache arm, 4B `calibrated`, 2026-12-09.** Same instance,
filesystem and windows as `s03`, runner code of `05f5b723`, step `fastkv`.
Every pass ran to its deadline with no failed request, and every check passed.
The FP8 KV cache held 4,117,681 tokens against 2,065,041 with BF16 (1.99×):
the align-mode GDN snapshots did not limit the gain.

Averaged over seeds 0–2, BF16 (`s03`) → FP8 (`s04`):

| Sessions | Requests | Mean | P99 | P99.9 | Max | >60 s | Hit rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 561 → 597 | 10.03 → 2.26 (−77.4%) | 53.8 → 52.2 | 94.8 → 55.5 | 102 → 56 | 13.7 → 3.0 | 0.835 → 0.951 |
| 32 | 628 → 555 | 9.02 → 14.33 (+58.9%) | 89.7 → 115.0 | 350.4 → 201.6 | 396 → 251 | 20.3 → 43.3 | 0.753 → 0.876 |

**Reading: the cliff does not move** by the frozen test: at 32 sessions the
mean rises 59% and 12% fewer requests complete. Below that, the larger cache
helps a lot: at 16 sessions seed 1 (the near-1M-token sessions) goes from a
28.6 s to a 5.8 s mean, and the other seeds stay sub-second.

- **Why 32 sessions get worse.** The FP8 cache recomputes half as many tokens
  (seed 1: 10.7M against 22.2M) yet serves fewer: from the server's 10 s
  throughput lines, busy FP8 passes computed about 19–25K uncached tokens/s
  against 30–33K for BF16. FP8 attention (FA3, head dimension 256) costs
  about 30% at these 100K–1M-token contexts, extending the length trend in
  [`kv01`](../h100_serving/README.md#run-log) (+7% above 16K). Once even
  4.1M tokens are exceeded, the slower recompute dominates.
- **The tail improves at both levels.** P99.9 and the maximum fall (251 s
  against 396 s at 32 sessions), since more sessions stay cached.
- The user ruled out an FP8 KV cache for the 4B (2026-12-10); the 4B keeps
  BF16 KV with the host-memory tier (`s05`).

**`s05`, host-memory offloading arm, 4B `calibrated`, 2026-12-10.** Lambda
`gpu_1x_h100_sxm5` in us-south-2 (campaign `offload-s05`) with no persistent
filesystem: compiler caches were restored from the box archive into a local
directory set as `GLEIPNIR_H100_FS`. Runner code of `a3ac21b3`, same windows
as `s03`. The first start failed before any pass: `/dev/shm` holds the host
tier and defaulted to 113 GiB free, below the 150 GiB asked (files kept in
`results|logs/.../s05_shm_failed/`). After `mount -o remount,size=190G
/dev/shm` the tier came up at 161.06 GB and the sweep ran. Every pass ran to
its deadline with no failed request, every check passed, the guard skipped
no tail store, and the scheduler priced host-tier tokens in every pass that
had them. Copies ran at 54.7 GB/s: at most 1,043 GB were reloaded per pass,
in 19 s of its 600 s.

Averaged over seeds 0–2, `s03` (BF16, no tier) → `s05` (BF16 + 150 GiB host
tier, host-aware cost):

| Sessions | Requests | Mean | P99 | P99.9 | Max | >60 s | GPU / host hit rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 172 → 210 | 8.84 → 0.22 (−97.5%) | 49.0 → 1.7 | 53.3 → 5.4 | 54 → 6 | 6.7 → 0 | 0.858 → 0.920 / 0.052 |
| 16 | 561 → 619 | 10.03 → 0.33 (−96.7%) | 53.8 → 3.9 | 94.8 → 6.9 | 102 → 7 | 13.7 → 0 | 0.835 → 0.894 / 0.076 |
| 32 | 628 → 700 | 9.02 → 8.76 (−2.9%) | 89.7 → 73.6 | 350.4 → 101.1 | 396 → 106 | 20.3 → 36.0 | 0.753 → 0.612 / 0.290 |

**Reading: not met.** At 32 sessions more requests complete (+11.5%), but
the mean falls 2.9%, not the 25% the rule asks; 8 and 16 sessions do not
regress. By seed at 32 sessions: seed 0 completes 683 → 906 requests (mean
10.2 → 8.5 s), seed 2 582 → 696 (6.1 → 1.2 s), seed 1 620 → 499 (10.8 →
16.6 s).

- **Below 32 sessions the tier removes the cliff.** The cliffs at 8 and 16
  sessions in `s03` came from seed 1 (its near-1M-token sessions); with the
  tier, seed 1 at 16 sessions goes from 176 requests at a 28.6 s mean to 338
  at 0.33 s, and recomputes 1.5M tokens instead of 10.9M. Seeds 0 and 2 were
  already sub-second and stay there.
- **At 32 sessions the tail closes but the mean does not move.** The maximum
  falls from 396 s to 106 s, so requests that `s03` starved now finish,
  many of them after 60 s (the count over 60 s rises). Seed 1 recomputes
  half the tokens of `s03` (10.6M against 22.2M) yet completes fewer, larger
  requests: its GPU hits halve (59M → 30M tokens) as host reloads displace
  other sessions' blocks from the GPU cache. Copy time is not the cause; the
  replay does not isolate which ordering effect is.
- Offloading and the host-aware cost were tested together, so the gains are
  credited to both. Though the rule was not met, the user adopted the tier
  for the image (2026-12-10), together with the host-aware cost, for the
  bounded worst case at 32 sessions and the gains below it. At 32 sessions
  the tier shifts latency rather than removing it: P50 2.5 → 1.6 s, P90
  18.3 → 30.5 s, P95 42.1 → 45.9 s, P99 89.7 → 73.6 s; the slowest 1% of
  requests carry 12% of total latency against 21%.

**`s06`, larger host tier at 32 sessions, 4B `calibrated`, 2026-12-10.**
Lambda `gpu_1x_h100_sxm5` in us-southeast-1 (campaign `image-h100`,
filesystem `gleipnir-h100`), after the image check, runner code of
`556141b5`. `/dev/shm` was remounted at 200G; the image's `auto` sizing chose
186 GiB (216.8 GiB available minus the 30 GiB reserve), about 6.1M tokens
against `s05`'s 4.9M. Startup 170 s. Every pass ran to its deadline with no
failed request; no tail store was skipped; the scheduler priced host tokens
1,212 times. During seed 2 the server's private memory was 5.8 GiB and 22.5
GiB stayed available (`host_memory_seed2.log`).

At 32 sessions, `s05` (150 GiB) → `s06` (186 GiB):

| Seed | Requests | Mean | P99 | Max | >60 s | GPU / host hit rate | Recomputed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 906 → 1,313 | 8.48 → 3.23 | 102.3 → 79.2 | 112 → 110 | 45 → 18 | 0.706 / 0.209 → 0.752 / 0.193 | 12.1M → 11.8M |
| 1 | 499 → 400 | 16.62 → 26.05 | 98.8 → 102.1 | 179 → 206 | 63 → 92 | 0.414 / 0.438 → 0.263 / 0.590 | 10.6M → 8.9M |
| 2 | 696 → 722 | 1.19 → 0.37 | 19.5 → 5.4 | 27 → 7 | 0 → 0 | 0.717 / 0.223 → 0.715 / 0.256 | 5.4M → 2.8M |
| Mean | 700 → 812 | 8.76 → 9.88 | 73.6 → 62.2 | 106 → 108 | 36.0 → 36.7 | 0.612 / 0.290 → 0.577 / 0.346 | 9.4M → 7.8M |

**Reading: not met** (mean +12.8%, requests +15.9%; the rule asks −10% and
more requests). The larger tier helps the two seeds whose live contexts fit
in it or nearly do (seed 2 peaks at 5.0M tokens: every request under 7 s;
seed 0 at 5.8M: 45% more requests at a third of the mean) and hurts seed 1,
whose near-1M-token sessions peak at 6.9M: recomputation falls, but GPU hits
fall further (29.8M → 16.0M tokens) as host reloads displace GPU blocks, and
prompt throughput drops from 119K to 102K tokens/s. With three seeds this
far apart, the seed mean mostly tracks seed 1. The tier size is not the
limit for seed 1; how reloads compete for the GPU cache is.

**`s07`, reload-aware scheduling at 32 sessions, 4B, 2026-12-11.** Lambda
`gpu_1x_h100_sxm5` in us-south-3 (campaign `sched-h100`, filesystem
`gleipnir-h100-south3`), on driver 580.105.08 after the in-place upgrade,
runner code of `1e5275ab`; `auto` tier of 187 GiB. Every pass ran its 600 s
with no failed request and no skipped tail store. A first dry run
(`s07dry_strict_check`, 120 s, `displace_protect`) failed the receipt check
that protection moved something: nothing was under eviction pressure, so
the check now applies only when the head's predicted displacement is
positive. It also showed that host-loaded admissions lost their scheduler
record (they are admitted later, from vLLM's KV-loading queue), fixed in
`1e5275ab` by recording each decision when it is made. The second dry run
(`s07dry`, 644 requests) recorded 692 admissions: 609 with a decision, 59 of
them host-loaded. The other 83 were admitted while a host load was in
flight, when vLLM admits the next waiting requests without calling the
scheduler; that happens in every arm. Building the cache view took about
5 ms per decision (11–13 s per arm over three passes).

| Arm, seed 0 / 1 / 2 | Requests | Mean (s) | P99 (s) | >60 s | GPU / host hit rate | Recomputed | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| `calibrated` | 1,312 / 387 / 723 | 3.08 / 27.79 / 0.35 | 73.3 / 108.7 / 4.7 | 16 / 102 / 0 | 0.756 / 0.290 / 0.715 ; 0.189 / 0.565 / 0.255 | 11.8 / 8.5 / 2.8M | 2.44 / 1.00 / 0M |
| `protect` | 1,308 / 527 / 723 | 3.64 / 14.11 / 0.34 | 89.1 / 98.1 / 4.5 | 22 / 61 / 0 | 0.771 / 0.434 / 0.717 ; 0.168 / 0.461 / 0.253 | 12.7 / 8.1 / 2.8M | 2.22 / 2.85 / 0M |
| `displace` | 1,323 / 483 / 723 | 3.15 / 19.75 / 0.35 | 80.4 / 150.3 / 4.4 | 16 / 79 / 0 | 0.766 / 0.423 / 0.713 ; 0.174 / 0.459 / 0.257 | 12.9 / 8.2 / 2.8M | 3.40 / 0.64 / 0M |
| `displace_protect` | 1,312 / 529 / 723 | 3.83 / 14.18 / 0.38 | 97.1 / 98.5 / 5.9 | 25 / 61 / 0 | 0.758 / 0.415 / 0.717 ; 0.181 / 0.481 / 0.253 | 12.9 / 8.1 / 2.8M | 2.66 / 3.06 / 0M |

"Lost" is the recorded tokens recomputed because the session's context had
been evicted from both tiers. Seed means against `calibrated` (807
requests, mean 10.41 s, P99 62.2 s):

| Arm | Requests | Mean | P99 | Rule at 32 sessions |
|---|---:|---:|---:|---|
| `protect` | 853 (+5.6%) | 6.03 (−42.1%) | 63.9 (+2.7%) | met |
| `displace` | 843 (+4.4%) | 7.75 (−25.6%) | 78.4 (+25.9%) | not met (P99) |
| `displace_protect` | 855 (+5.9%) | 6.13 (−41.1%) | 67.1 (+7.9%) | met |

`calibrated` reproduced `s06` (seed 1: 387 against 400 requests, mean 27.8
against 26.1 s). The gain is seed 1's, where the near-1M-token sessions
overflow both tiers: protecting the waiting sessions' blocks raised its GPU
hit rate from 0.29 to 0.43, completed 36% more requests and halved the mean.
On seed 0 protection cost 18% of mean latency and 22% of P99; seed 2 never lost
a context. `protect` and `displace_protect` are within 3% of each other, so the
rule selects `protect`, the simpler, for `s08`.

**`s08`, `calibrated` and `protect` at 8 and 16 sessions, 2026-12-11.** Same
instance, tier and code as `s07`. Every pass ran its 600 s with no failed
request.

| Seed means | Requests | Mean (s) | P99 (s) | GPU / host hit rate | Rule |
|---|---:|---:|---:|---:|---|
| 8 sessions: `calibrated` → `protect` | 210 → 210 | 0.21 → 0.21 (+0.4%) | 1.7 → 1.7 | 0.920 / 0.052 both | met |
| 16 sessions: `calibrated` → `protect` | 619 → 618 | 0.33 → 0.33 (+0.1%) | 4.0 → 3.9 | 0.893 / 0.077 both | met |

At these loads no admission was predicted to evict a waiting session's
context, so `protect` never moved an entry and made the same decisions as
`calibrated`; the differences are run-to-run noise. **Reading: met.**
`protect` is selected for the image; `s09` decides whether it is also the
default without the host tier.

**`s09`, `protect` without the host tier at 32 sessions, 2026-12-11.** Same
instance and code, no host tier (as `s03`). Every pass ran its 600 s with no
failed request. The instance was terminated after the results were copied
to the Storage Box; the scripts that chained `s08`'s rule into `s09` and the
analysis scripts are in `logs/lambda/prefill_scheduling/sched-h100_chains/`.

| Seed 0 / 1 / 2 | Requests | Mean (s) | P99 (s) | P99.9 (s) | Max (s) | >60 s | GPU hit rate | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `calibrated` | 640 / 605 / 564 | 11.10 / 11.78 / 6.91 | 123.9 / 161.5 / 53.3 | 331 / 573 / 125 | 391 / 669 / 125 | 28 / 29 / 4 | 0.786 / 0.708 / 0.726 | 15.3 / 20.6 / 17.6M |
| `protect` | 654 / 651 / 601 | 10.94 / 9.73 / 5.25 | 122.8 / 92.3 / 45.1 | 334 / 714 / 128 | 405 / 733 / 128 | 29 / 14 / 3 | 0.793 / 0.715 / 0.748 | 15.0 / 21.9 / 17.3M |

Seed means: requests 603 → 635 (+5.4%), mean 9.93 → 8.64 s (−13.0%), P99
112.9 → 86.7 s (−23.2%). **Reading: met.** `protect` becomes the default
whenever prefix caching is on, with or without the tier. The gain is smaller
than with the tier (−42%), likely because without it a lost context is
gone from the only tier and protection can only change whose. The extreme
tail did not improve: P99.9 and the worst wait rose on seed 1 (573 → 714 s,
669 → 733 s), as `calibrated`'s did against FCFS.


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

## Running

Runs on a Lambda `gpu_1x_h100_sxm5` in us-southeast-1 with the
`gleipnir-h100` filesystem, set up as in [`h100_serving`](../h100_serving/).
`calibrated` runs first on each model, because it measures x:

```bash
experiments/serving/prefill_scheduling/driver.sh s01 "4b:calibrated 4b:srjf 4b:fcfs"
```

Results go to `results/prefill_scheduling/<session>/<model>_<policy>/`
(`<workload>_seed<s>_x<f>.json` per pass, `summary.json`, `workloads.json`
with prompt hashes and token counts, `scheduler.json`), x to
`<model>_calibration.json`, server logs to
`logs/lambda/prefill_scheduling/<session>/`.

## Run log

No runs yet.

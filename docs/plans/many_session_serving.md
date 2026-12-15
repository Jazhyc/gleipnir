# Many agent sessions per GPU

Status: aspiration, not a scheduled objective (user, 2026-12-15); revisit
once Gleipnir 2 serves on Qwen4-35B-A3B.
Date: 2026-12-15.

Question: how many concurrently active agent sessions can one GPU monitor,
each gated on every action, before latency collapses? Could it reach the
hundreds, or 1024? Our measured limit is far below that. On an H100 the 4B's
cache cliff is at about 16 TraceLab sessions, and at 32 the `protect`
scheduler with the host-memory tier gives a mean of a few seconds
([finding](../findings/serving/h100_tracelab_scheduling.md)).

## Where a single GPU runs out

Rough estimates, not measurements: TraceLab numbers from the
[replay](../../experiments/serving/prefill_scheduling/README.md), Qwen 4
numbers from the [base decision](../decisions/evaluation/qwen4_35b_gleipnir2_base.md),
for Qwen4-35B-A3B with NVFP4 KV on one B200 at 1024 sessions.

- **Compute is close.** A session's new tokens arrive at about 2K per round
  every ~14 s, so 1024 sessions need roughly 100–150K new tokens/s against
  about 63K/s for a cold 1M-token prefill (more at shorter contexts):
  within 1–3× of one GPU, but only with batching. At about 70 requests/s,
  one request at a time is no longer possible.
- **Memory is the wall.** Live contexts total roughly 150–200M tokens. The
  B200 cache holds 15–23M (about 7 KB per token, inferred from the cache
  size), host memory perhaps 35M more, so roughly 1.3 TB has to live on NVMe.
- **Bandwidth is tight.** If most requests reload ~1.3 GB of context, that is
  about 80 GB/s, against the 55 GB/s we measured over PCIe Gen5.

## Candidate techniques

Most promising first:

1. **Fetch only the KV sparse attention reads.** Qwen 4's attention reads
   the blocks its indexer selects. Keep the indexer cache on the GPU, the
   full KV on host or NVMe, and fetch only the selected blocks: reload
   traffic shrinks by orders of magnitude, and reloads stop displacing other
   sessions' blocks. Fetching must reproduce the selection exactly; block
   selection already needs `canonical_topk.py` to be repeatable above 2,048
   tokens. ShadowKV and InfiniGen do this with approximate selection for
   dense models. The indexer cache's size per token is unmeasured.
2. **Use the turn structure.** Tool loops run about 8 s between steps, human
   pauses about 150 s. Prefetch a session's KV while its tool runs, and evict
   sessions waiting on a person first; an extension of `protect`. Prior work:
   [Continuum](https://arxiv.org/abs/2511.02230) (TTL-pinned KV during tool
   calls), InferCept, TokenCake, [TripleKV](https://arxiv.org/abs/2611.25112),
   [EfficientAgent](https://arxiv.org/abs/2609.33762).
3. **Batch across sessions.** At tens of requests per second, fixed
   per-request overhead outweighs the latency won by serving one at a time.
4. **Streamed reloads.** Load host-tier KV layer by layer into a staging
   buffer instead of installing a whole context in the GPU cache: the
   remaining reload-displacement problem in the finding. Paged attention
   allocates a request's blocks in every layer at once, so this is an engine
   change. A partial step is to demote a giant reloaded prefix to
   evict-first once its request finishes.
5. **A session-contiguous SSD tier.** Store each session's KV contiguously
   by layer, not in 528-token paged blocks, so restores read sequentially.
   [Tutti](https://arxiv.org/abs/2605.03375) finds naive SSD restores leave
   the GPU idle over 70% of the time; [Swarm](https://arxiv.org/abs/2603.17803)
   and [KVDrive](https://arxiv.org/abs/2605.18071) spread KV over several
   SSDs.
6. **Hardware with a faster host link.** Grace's memory over NVLink-C2C has
   several times PCIe's bandwidth, but copies need large contiguous chunks:
   [SuperInfer](https://arxiv.org/abs/2601.20309) reports that frameworks use
   under 5% of it with paged blocks.
7. **Cache-aware routing over several GPUs.** Past one GPU, sticky routing by
   session with a load-aware override (Mooncake's Conductor, Qin et al., FAST
   2025, arXiv 2407.00079). Round-robin would repeat `fcfs`'s 0.5% hit rate
   past the cliff.

Even with all of these, one GPU probably tops out at a few hundred sessions.
A better target may be cost per monitored session-hour across a small pool.

## First steps, when picked up

1. Re-measure the cache cliff for Gleipnir 2 on the TraceLab replay: its KV
   per token sets how many sessions one GPU holds.
2. Build a trace-driven simulator (CPU only) fitted to measured costs:
   prefill rate against context length, the cost of a cache hit, copy
   bandwidth, tier sizes, and our scheduler and eviction rules. Check it
   against the `s03`–`s09` runs, then use it to rank the techniques above and
   size a pool for 64–1024 sessions.
3. The replay driver (`run.py --concurrency N`) accepts any count, but sends
   each slot's opening context one at a time before the clock starts, about
   an hour at 1024 sessions; large runs need parallel or skipped warm-up.

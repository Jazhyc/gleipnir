# The version 2 image on a B300: speed, 4-bit n-gram table, up to 512 sessions

Status: completed.
Date: 2026-12-31.

Questions and rules: the
[contract](../../../experiments/serving/gleipnir2_h100/README.md#one-b300-at-128-to-512-sessions-user-2026-12-31-frozen-before-its-runs).
One Runpod B300 SXM6 (US-WA-2, driver 595.112.07), image `2.0-rc7` with this branch's
code, stable vLLM 0.36.0, NVFP4 weights of seed 2. Results: `results/gleipnir2_b300/`.

**The stack check passes.** On the 96 trajectories, one request at a time:

| | Nightly, 2026-12-23 | Image, BF16 table | Image, 4-bit table |
|---|---:|---:|---:|
| Prompt tokens/s (text) | 187.7K | 191.3K, 190.9K | 190.9K, 190.9K |
| Median latency | 57 ms | 54 ms | 54 ms |
| 1.04M-token prompt | - | 10.1 s | 10.1 s |
| GPU cache | - | 29.6M tokens | 34.4M |
| Score shift from the nightly, mean / largest | - | 0.005 / 0.089 | 0.018 / 0.132 |

- Repeats and restarts score identically; no decision changes at 0.5.
- **The 4-bit table meets its rule** and frees 27 GiB. The adopted stack's table was BF16,
  not 8-bit. On a 1.04M-token prompt made of joined trajectories the two tables score
  0.31 and 0.02, so shipping it needs ID and OOD first.
- Ready in 76 s (31 s of it recording 103 graph sizes; the H100 records 37 in 10 s), 378 s
  without the B300's compiled kernels. Those are saved, not yet in the image.

**One B300 keeps up with 256 sessions, not 512.** TraceLab replay, seed 0 only, 4-bit
table, 200 GiB host tier with the SSD tier, `short-first`:

| Sessions | Mean | Median | P99 | Maximum | Requests, share of the simulation's | New tokens/s | GPU busy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.158 s | 0.082 s | 1.47 s | 18 s | 5,618, 99% | 59K | 47% |
| 256 | 0.488 s | 0.161 s | 8.05 s | 142 s | 10,899, 98% | 106K | 80% |
| 512 | 6.95 s | 0.568 s | 144 s | 692 s | 11,270, 51% | 85K | 64% |

(H100 at 128 sessions, same seed: mean 2.32 s, median 0.62 s, 3,845 requests.)

- **At 512 the GPU's speed was not the limit** (the hypothesis was that it would be): it was busy
  64% of the time and computed fewer new tokens than at 256. 376M tokens were loaded back from
  host memory or SSD, against 97M at 256. No evicted token was recomputed, so the disk
  was large enough. Loads (at most four at once) and 77 s of scheduler bookkeeping
  are the suspects; neither was isolated.
- New sessions and compactions carry the wait: at 512, 90 first requests average 214 s
  and 181 compactions 106 s, against a median of 0.55 s for ordinary steps.
- The SSD tier wrote 490, 940 and 1,138 GB. At 256 sessions it and host memory returned
  162K tokens/s, about what the GPU can compute.

**Export bug.** The draft (MTP) head's only layer is also numbered 0, and the NVFP4 export wrote both
to one file; which survived depended on set order. December's export was right by
chance: the fixed one reproduces 72 of its 73 weight files, and the last now also keeps the
draft head's experts, which scoring never runs.

Not measured: ID and OOD on this stack, other seeds.

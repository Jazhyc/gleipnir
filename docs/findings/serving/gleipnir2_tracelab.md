# Gleipnir 2 serving many agent sessions on an H100

Status: completed.
Date: 2026-12-31.

Question: how does the version 2 image serve many agent sessions at once with
prefix caching, and do cached-first order and a host-memory cache tier help?
[Contract](../../../experiments/serving/gleipnir2_h100/README.md#tracelab-replay-contract-frozen-2026-12-30-before-its-runs).

One Lambda H100, image `2.0-rc4`, one request at a time, 600 s a pass, the
sessions, windows and seeds the [4B was measured with](h100_tracelab_scheduling.md).
The n-gram table is in host memory, which takes the GPU cache from 1.57M to
**4.77M tokens** (4B: 2.07M) for 2% less speed on the 96 trajectories and the same scores.
Prompts are random words, so this measures speed only.

**Result.** At 32 sessions, seed means (requests summed):

| | Mean | P99 | Requests | Tokens from cache |
|---|---:|---:|---:|---:|
| `fcfs` | 4.59 s | 42.5 s | 2,678 | 88.7% |
| `protect` | 1.99 s | 20.2 s | 2,970 | 90.5% |
| `protect`, 150 GiB host tier | **0.31 s** | **3.9 s** | **3,770** | about 96% |
| Gleipnir 4B, `protect` (vLLM 0.31) | 8.64 s | 89.0 s | 1,906 | 75% |

- **`protect` meets its rule** (mean -57%, P99 -53%, requests +11%) and is the
  image's first order under `--prefix-caching`, since replaced by the short-first order below. At 8 and 16 sessions (seed 0) it
  matches `fcfs`: means 0.18 and 0.29-0.31 s. Its gain is the order; it never had
  to move a block.
- **The host tier meets its rule** (mean -84%, requests +27%) and is the option
  `--kv-offload-gib`. Hit rates reach the ceiling of about 97% that new tokens
  leave; without it, about two thirds of the tokens computed at 32 sessions were
  recomputed ones. It needed `--shm-size` and about a minute more to start (since replaced,
  see the automatic cache below).
- **Single scores depend on what was cached**: between `fcfs` and `protect` 8% of
  the common requests differ, by up to 0.39, because a resumed prefill is split
  at other steps. On Gleipnir 1 the same shifts left ID and OOD unchanged
  ([record](../../../experiments/serving/serving_concurrency/README.md#prefix-caching-and-score-identity));
  not measured on Gleipnir 2.
- **64 sessions still work; 128 overload the server** (2026-12-31, image
  `2.0-rc5`, `protect`, 150 GiB host tier, seed 0, the busiest set):

  | Sessions | Mean | P50 | P99 | Max | Requests | From cache |
  |---:|---:|---:|---:|---:|---:|---:|
  | 32 | 0.41 s | 0.14 s | 4.8 s | 17 s | 2,177 | 96% |
  | 64 | 0.95 s | 0.26 s | 7.2 s | 58 s | 3,427 | 96% |
  | 128 | 5.42 s | 2.67 s | 67.6 s | 603 s | 3,430 | 94% |

  128 sessions got no more answers than 64: the server was busy throughout, and
  took 139 s more to finish what was queued. About 9.5M of
  the 29.3M tokens it computed were evicted ones (2M at 64 sessions). Under overload `protect` delays large
  uncached sessions most: 35 requests waited over a minute, up to 603 s for a
  new 702K-token session.
- **An SSD tier behind the host tier misses its rule** (same set and image, with
  `gleipnir.serving.ssd_tier`):

  | Sessions | Tier | Mean | P50 | P99 | Max | Requests | Tokens computed |
  |---:|---|---:|---:|---:|---:|---:|---:|
  | 64 | host | 0.95 s | 0.26 s | 7.2 s | 58 s | 3,427 | 22.0M |
  | 64 | host + SSD | 0.88 s | 0.26 s | 6.6 s | 26 s | 3,503 | 20.5M |
  | 128 | host | 5.42 s | 2.67 s | 67.6 s | 603 s | 3,430 | 29.3M |
  | 128 | host + SSD | 4.72 s | 3.55 s | 23.5 s | 160 s | 3,371 | 19.6M |

  At 128 the mean falls 13% (rule: 25%) and requests fall 2% (rule: more). It does
  what a cache can: nothing is recomputed, the queue no longer takes 139 s to
  clear, and P99 falls 65%. But the GPU stays busy throughout, and sessions that
  would have waited minutes now compete with the rest, so the median rises.
  Better caching alone has nothing left to save there; with the order below it does.
- **Where the time goes** (server clock, 128 sessions with the SSD tier): a request
  takes about 25 ms plus 20 ms per 1,000 new tokens and 20 ms per 100K tokens
  of context. The 69 prompts with 64K or more new tokens, 2%, took 226 of about
  600 s, at 46K tokens/s.
- **Shortest-first order is lost once sessions must be loaded back.** vLLM starts
  loads for every waiting request that fits and then serves those first, in
  arrival order of the loads; `PrefillScheduler` does not reorder while any are
  held. At 128 sessions 2,029 of 3,371 requests were admitted that way, the short
  ones with a median wait of 5.0 s, against 0.4 s for short ones that it picked from the
  GPU's cache. All results above with a host tier include this.
- **Ranking every request together, with the SSD tier, meets its rule at 128**
  (`PrefillScheduler._interleave`: running, loaded and waiting requests in one order,
  long prompts paused between steps of 32K tokens; same set and image):

  | Order | Tier | Mean | P50 | P90 | P99 | Max | Requests |
  |---|---|---:|---:|---:|---:|---:|---:|
  | before | host | 5.42 s | 2.67 s | 7.4 s | 65 s | 603 s | 3,430 |
  | before | host + SSD | 4.72 s | 3.55 s | 9.4 s | **23 s** | **160 s** | 3,371 |
  | short-first, uncached tokens | host | 4.56 s | **0.50 s** | 2.4 s | 131 s | 617 s | 3,574 |
  | short-first, wait for size | host + SSD | **2.31 s** | 0.61 s | **2.1 s** | 44 s | 486 s | **3,839** |

  The last row also has bookkeeping of 1.3 ms a step instead of 7. Both halves are needed: with
  the host tier alone 7.4M of 28.7M computed tokens were evicted ones, and those sessions
  waited minutes; with the SSD none were. The cost is the tail: 29 requests (0.8%) waited over a
  minute, against 10 before with the SSD, mostly sessions of over 200K new tokens.
- **Over three seeds the short-first order wins at 128 sessions and is no slower at 32**
  (seed averages, requests summed; both orders with the prompt handling below, except
  the old order's seed 0 at 128):

  | Sessions | Order | Mean | P50 | P99 | Max | Requests |
  |---:|---|---:|---:|---:|---:|---:|
  | 128, SSD | `protect` | 3.83 s | 2.43 s | 22.1 s | **104 s** | 10,161 |
  | 128, SSD | `short-first` | **1.72 s** | **0.60 s** | 26.5 s | 254 s | **11,262** |
  | 32 | `protect` | 0.318 s | 0.112 s | 3.8 s | **8.7 s** | 3,701 |
  | 32 | `short-first` | **0.217 s** | 0.110 s | **2.5 s** | 10.8 s | **3,955** |

  Its frozen rule passed at 128 and missed at 32, on an estimated 25 ms for prompt handling
  that older passes lacked (median +14%, limit 10%). The `protect` row at 32 was measured
  afterwards to replace that estimate and shows no slowdown. The user therefore made
  the short-first order the image's default (2026-12-31; `--order protect` restores the old one)
  ([record](../../../experiments/serving/gleipnir2_h100/README.md#three-seeds-at-128-and-32-user-2026-12-31-frozen-before-its-runs)).
  Per seed at 128, P99 went from 23.5 to 43.8, 22.5 to 16.9 and 20.4 to 18.7 s. 64, 16 and
  8 sessions, and 32 or 128 without a host tier, are not measured with it.
- **Time grows evenly with context**, without a step at 262K. Handling the prompt on the
  CPU was the larger part at 1M; with `gleipnir.serving.long_prompts` 2,048 new tokens take
  78 ms on 100K cached tokens (92 before) and 201 ms on 1M (354 before), scores identical
  ([test](../../../experiments/serving/gleipnir2_h100/README.md#context-length-and-request-time-user-2026-12-31-frozen-before-its-run)).
  The C++ parser brings them to 73 and 138 ms. At 128 sessions this does not show (seed 0:
  2.31 s before, 2.32 s after). Only the three-seed table above includes it.
- **vLLM's own file tier is slower.** It looks files up in the background (2.2 s mean
  wait at 128) and reads a session on one thread (1 GB/s; `ssd_tier` 7 GB/s). At 64
  sessions it gave 0.79 s, so differences of 0.1 s there are run-to-run noise.
- **64 sessions** (released image `2.0`, `short-first`, 150 GiB host cache, no SSD, three seeds): mean 0.43 s,
  median 0.20 s, P99 5.2 s, 8,165 requests.
- **Against the 4B with a host cache too** (32 sessions, seed means): 6.0 s with 187 GiB
  ([`s07`](h100_tracelab_scheduling.md#reload-aware-scheduling): 3.64, 14.11 and 0.34 s) against 0.217 s here with 150 GiB. Use this
  pair in public, not the 8.64 s without one. A cached token takes 7.0 KB (31.9 GiB for 4.91M tokens) against 33 KB.
- **Limits.** One host; seeds 1 and 2 ran only 32 and 128 sessions; the 4B ran on vLLM
  0.31 with another cache size, so its row compares deployments, not models.

The first trial's token-count check found that the fast tokenizer split 201
vocabulary entries that Qwen 4's tokenizer takes whole (加拿大, " szexf"), so
text prompts holding one were scored on other tokens. Fixed in `gigatoken_json.py`,
which now checks every entry. Runs on token ids, ID and OOD included, were
unaffected; the B300 stack's tokenizer file must be rebuilt.

- **Automatic host cache** (user, 2026-12-31; one H100 with 218 GiB available, image `2.0` with
  its last layer; [plan](../../../experiments/serving/gleipnir2_h100/README.md)).
  `--prefix-caching` alone now takes 167-168 GiB of ordinary memory, with no `--shm-size`.

  - Start: 116 and 110 s, against 95 and 94 s with the cache off; filling it takes 12-18 s.
    `docker stop` takes 5 s.
  - Scores of the 96 trajectories are identical with the cache on and off, and when all 1.09M
    cached tokens are read back from host memory (5.3 s, against 19.1 s recomputed).
  - A container limited to 120 GiB chose 70 GiB and peaked at 92 GiB.
  - 32 sessions, seed 0: mean 0.281 s, median 0.131 s, P99 3.38 s, 2,356 requests, as with
    150 GiB in `/dev/shm` (0.276 s, 2,384). Only 3% of tokens came from host memory here.
  - At least 23.8 GiB of host memory stayed available.
  - Not measured: B200 and B300, whose hosts can have more memory to fill.

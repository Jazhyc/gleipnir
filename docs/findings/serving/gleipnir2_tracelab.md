# Gleipnir 2 serving many agent sessions on an H100

Status: completed.
Date: 2026-12-30.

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
  image's order under `--prefix-caching`. At 8 and 16 sessions (seed 0) it
  matches `fcfs`: means 0.18 and 0.29-0.31 s. Its gain is the order; it never had
  to move a block.
- **The host tier meets its rule** (mean -84%, requests +27%) and is the option
  `--kv-offload-gib`. Hit rates reach the ceiling of about 97% that new tokens
  leave; without it, about two thirds of the tokens computed at 32 sessions were
  recomputed ones. It needs `--shm-size` and about a minute more to start.
- **Single scores depend on what was cached**: between `fcfs` and `protect` 8% of
  the common requests differ, by up to 0.39, because a resumed prefill is split
  at other steps. On Gleipnir 1 the same shifts left ID and OOD unchanged
  ([record](../../../experiments/serving/serving_concurrency/README.md#prefix-caching-and-score-identity));
  not measured on Gleipnir 2.
- **Limits.** One host; seeds 1 and 2 ran only 32 sessions; the 4B ran on vLLM
  0.31 with another cache size, so its row compares deployments, not models.

The first trial's token-count check found that the fast tokenizer split 201
vocabulary entries that Qwen 4's tokenizer takes whole (加拿大, " szexf"), so
text prompts holding one were scored on other tokens. Fixed in `gigatoken_json.py`,
which now checks every entry. Runs on token ids, ID and OOD included, were
unaffected; the B300 stack's tokenizer file must be rebuilt.

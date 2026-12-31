# Gleipnir 2 35B on one H100

Status: speed, ID and OOD done 2026-12-30 ([finding](../../../docs/findings/serving/gleipnir2_h100_serving.md)); packaged as the [version 2 image](../../release_serving/gleipnir2/README.md).

Serve the release candidate (seed 2) on one H100 with stable vLLM 0.36.0, then
cut overhead on the 96 agent trajectories, one request at a time. Plan and
frozen quality rule: [plan](../../../docs/plans/gleipnir2_h100_serving.md).

| File | What it does |
|---|---|
| `export.py` | Merges the adapter into Qwen's block-FP8 layout ([`qwen4_fp8`](../../../src/gleipnir/adapters/qwen4_fp8.py)) |
| `setup.sh` | Runtime, checkpoints, block selection patch and export on a new Lambda host |
| `trial.sh` | One configuration: timed offline passes, scores twice, a few traces; optionally the served benchmark |
| `queue.sh` | Trials in a row from a file |
| `kernels.py` | GPU time by kernel name over a trial's traces |
| `qsa_grouped.py` | Grouped sparse attention for Hopper; vLLM hook `qsa_grouped_hopper` in [`patches.py`](../qwen4_latency/patches.py) |
| `check_qsa.py` | That kernel against the stock one and FP32, with timings |
| `hc_hopper.py`, `check_hc.py` | Hyper-connections, exact or FP8 (`GLEIPNIR_HC=fp8up`, from 4K tokens), and their check |
| `threshold_select.py`, `check_select.py` | Block selection above 262K tokens, and its check against the stock selection |
| `shared_fold.py` | Shared expert folded into the routed kernel; no speedup, unused |
| `check_prefix.py` | Scores of turns continued from a cached prefix, with and without CUDA graphs |
| `quality.sh` | ID, then OOD, against the BF16 merge's predictions |
| `score_served.py` | The same through a running version 2 server |
| `export_fp8_projections.py` | FP8 projections beside NVFP4 experts, for a B200 or B300 |
| `tracelab_replay.py` | TraceLab agent sessions against the version 2 image |
| `tune_experts.py` | Sweep of vLLM's Triton expert kernel settings (no gain) |
| `check_topk.py` | Fast block selection against the full sort, on the GPU |

A change is **exact** when all 96 scores equal the baseline's. One that is not
exact is kept only if it repeats exactly and its scores stay close.

The final stack, offline and served (`GRAPHS`: the settings of the same name in
the image's [`serve.py`](../../release_serving/gleipnir2/serve.py), as JSON
without spaces; the measured runs also had its sizes below 256 tokens, which no
trajectory uses):

```bash
GLEIPNIR_HC=fp8up MODEL=$HOME/merged/s2-fp8-proj TEXT=1 HTTP=1 TRIAL=final \
  SERVE="--engram-config {\"cpu_offload\":false} --moe-backend deep_gemm --compilation-config $GRAPHS" \
  ENGINE="{\"engram_config\":{\"cpu_offload\":false},\"moe_backend\":\"deep_gemm\",\"compilation_config\":$GRAPHS}" \
  PATCHES="gated_norm_strided_gate qsa_grouped_hopper trim_last_layer_defer_residual hc_hopper qsa_threshold_select qwen4_fast_tokenize" \
  bash experiments/serving/gleipnir2_h100/trial.sh
```

The 4-bit n-gram table is a second export
([`qwen4_ngram_nvfp4`](../../../src/gleipnir/adapters/qwen4_ngram_nvfp4.py)):
`python -m gleipnir.adapters.qwen4_ngram_nvfp4 FP8_EXPORT BF16_BASE OUTPUT`.

Campaign `g2-h100` (Lambda, us-southeast-1), first rental 14:42 to 16:03 UTC, about $7,
terminated after 228 files were checksum-verified in `results/gleipnir2_h100/`
(compiler caches in `caches/`, export receipts in `receipts/`) and
`logs/lambda/gleipnir2_h100/`.

## TraceLab replay contract (frozen 2026-12-30, before its runs)

Question: how does the version 2 image serve many agent sessions at once, with
prefix caching on? The trace, windows, pacing and seeds are the
[4B's](../prefill_scheduling/README.md#tracelab-replay-contract-frozen-2026-12-09-before-its-runs):
8, 16 and 32 active sessions, 600 s a pass, seeds 0-2, 1,048,576-token limit.
4 sessions are left out, since the 4B never queued there. The prompts are
random words, so this measures speed, not detection.

- **Arms.** `fcfs`, the image with `--prefix-caching`; `protect`, the same with
  the order Gleipnir 1's image uses.
- **Image.** `2.0-rc4`: the n-gram table in host memory (user, 2026-12-30, before
  any pass), for a larger cache.
- **Hypothesis.** The cache is finite (4B: 2.1M tokens), so
  `fcfs` collapses once live contexts outgrow it and `protect` softens that.
- **Rule.** Make `protect` the image's order under `--prefix-caching` if, on
  seed means, it lowers mean latency by at least 10% at some level, never
  raises P99 by more than 10% and never completes more than 5% fewer requests.
- **Trimmed after seed 0** (user found 3.5 h long): at 8 and 16 sessions the
  arms were within 0.02 s of each other in mean latency, so seeds 1 and 2 run only
  32 sessions. The rule's seed means apply to 32 sessions.
- **Host-memory tier** (`--offload-gib 150`, frozen before its runs): 32 sessions,
  seeds 0-2, with the order the rule picks. It becomes an option of the image if it
  lowers mean latency by at least 25% and completes more requests.
- **Stop.** A trial pass that fails, or never hits the prefix cache, stops the
  runs until it is explained.
- **Results**: [finding](../../../docs/findings/serving/gleipnir2_tracelab.md);
  both rules were met.

### 64 and 128 sessions (user, 2026-12-31; frozen before its runs)

Question: where does the stack stop keeping up, and does an SSD tier behind the
host tier move that point? A simulation of the trace puts the live contexts at
10-14M tokens for 64 sessions and 23-25M for 128, against about 22M in 150 GiB,
and new tokens at 14-32K and 23-49K a second against the GPU's 63K.

- **Arms.** `protect` with the 150 GiB host tier (image `2.0-rc5`); the same with
  vLLM's file tier on the local SSD behind it. Seed 0 only, 600 s a pass.
- **Hypothesis.** 64 sessions fit the host tier, so the SSD changes little; at 128
  it saves recomputation, unless reading a session back is slower than computing
  it or the new tokens alone fill the GPU.
- **Rule.** The SSD tier becomes an option of the image if at 128 sessions it
  lowers mean latency by at least 25% and completes more requests, without
  raising mean latency at 64 by more than 10%.
- **Changed after the first SSD runs, before the second.** With vLLM's own file tier,
  64 sessions finished; the 128 pass stopped after 485 s on a client fault (an idle
  connection reused as the server closed it, now avoided). Its log showed two delays: a
  2.2 s mean wait for background lookups and one-thread reads at 1 GB/s. The arm is
  rerun with `gleipnir.serving.ssd_tier`, which looks up directly and reads on many
  threads; the rule stays the same and applies to that arm.
- **Result.** Rule not met: mean latency at 128 fell 13% and requests 2%.

### Interleaved scheduling (user, 2026-12-31; frozen before its runs)

`protect` lost its order once sessions had to be loaded back
([finding](../../../docs/findings/serving/gleipnir2_tracelab.md)), and a long prompt
held the GPU until it finished. `PrefillScheduler._interleave` ranks running,
loaded and waiting requests together before every step.

- **Arms.** The new order against the runs above, both with the 150 GiB host tier
  and no SSD: 128 and 64 sessions, seed 0, 600 s.
- **Expected** from a simulation with no evictions and free loads: at 128 a mean of 2.0 s
  and a median of 0.24 s, against 5.4 s and 2.7 s measured; P99 no better than 30 s.
- **Rule.** It becomes the image's order if at 128 mean and median latency fall by at least
  25%, no fewer requests complete, and at 64 mean latency does not rise.
- **Low load** (user, added while the 128 pass ran, before any result): 8, 16 and 32
  sessions, seed 0, same settings, against the earlier `protect` runs (32 with the host tier; 8
  and 16 without, where it was never read). Neither mean nor median latency may rise by
  more than 10% at any of them.
- **Result at 128.** Rule not met: median 0.50 s against 2.67, but mean 4.56 against 5.42
  (-16%) and P99 131 against 65; 3,574 requests against 3,430. 7.4M of the 28.7M tokens
  computed had been cached and evicted from the host tier, and the bookkeeping took
  7 ms per step. The user stopped the 64 pass and the low-load passes for a second version.

### Second version (user, 2026-12-31; frozen before its run)

- **Bookkeeping.** `WaitingView` reads each request's hits once per step and walks the
  eviction orders only as far as needed. Expected: under 2 ms per step.
- **Order.** `GLEIPNIR_SCHEDULER_STRETCH=2`: longest wait for its size first. Exponent chosen
  in a simulation whose cache was shrunk to the losses seen (mean 4.3 s and P99 144 s for
  the previous order; 4.3 s and 119 s for this one; without losses 1.9 s and 40 s).
- **Arm.** 128 sessions, seed 0, 600 s, 150 GiB host tier with the SSD tier behind it. The
  main-memory-only pass was stopped before it measured anything (user): order cannot
  recover evicted sessions.
- **Rule.** Adopted if mean and median latency fall by at least 25% against both earlier
  `protect` passes (host tier: 5.42 s and 2.67 s; with SSD: 4.72 s and 3.55 s) and no fewer
  requests complete than in either (3,430 and 3,371). P99 (65 s and 23 s) is reported.
- **Result.** Rule met: mean 2.31 s, median 0.61 s, 3,839 requests; P99 44 s, maximum 486 s.
  No evicted token was recomputed; bookkeeping 1.3 ms per step. Whether it holds back
  64 and fewer sessions is still to be measured before it becomes the image's default.

### Three seeds at 128 and 32 (user, 2026-12-31; frozen before its runs)

One seed is one draw of sessions. The low-load rule above ran nowhere yet; the user
chose 32 for it and left out 64, 16 and 8.

- **Arms.** New: the short-first order with stretch 2. Old: `prefill_scheduler.py` and `serve.py`
  of commit `6e7dcd39`. Both with the prompt handling below, including the C++ parser.
  - 128 sessions, host tier with SSD: new on seeds 0-2, old on seeds 1 and 2. The old
    seed 0 pass (4.72 s, 3.55 s, 3,371 requests) stands; it had the old prompt handling.
  - 32 sessions, host tier only: new on seeds 0-2, against the earlier `protect` passes.
- **Rule.** The new order becomes the image's default if both hold for the averages over
  the three seeds of each pass's mean and median latency:
  - 128: both at least 25% lower, and no fewer requests in total;
  - 32: neither more than 10% higher, after adding 25 ms to every new latency for the
    prompt handling the old passes lacked (its saving at 200K).
- **Reported, not judged.** Every seed, P99 and maximum; and the new order's seed 0 at 128
  with the new prompt handling against the earlier pass without it (2.31 s, 0.61 s).
- **Result: 128 passes, 32 misses, so the rule does not make the new order the
  default.** It is `--order short-first` (named `joint` during these runs); the user made it the default after the follow-up below.

  | Sessions | Seed | Mean, old to new | Median | P99 | Maximum | Requests |
  |---:|---:|---:|---:|---:|---:|---:|
  | 128 | 0 | 4.72 to 2.32 s | 3.55 to 0.62 s | 23.5 to 43.8 s | 160 to 481 s | 3,371 to 3,845 |
  | 128 | 1 | 3.26 to 1.42 s | 1.75 to 0.56 s | 22.5 to 16.9 s | 80 to 138 s | 3,291 to 3,635 |
  | 128 | 2 | 3.50 to 1.40 s | 1.97 to 0.63 s | 20.4 to 18.7 s | 71 to 142 s | 3,499 to 3,782 |
  | 32 | 0 | 0.413 to 0.280 s | 0.140 to 0.127 s | 4.8 to 3.4 s | 17 to 22 s | 2,177 to 2,355 |
  | 32 | 1 | 0.293 to 0.201 s | 0.111 to 0.104 s | 3.5 to 2.4 s | 4.9 to 5.1 s | 866 to 872 |
  | 32 | 2 | 0.227 to 0.170 s | 0.104 to 0.099 s | 3.3 to 1.5 s | 4.3 to 5.0 s | 727 to 728 |

  128: mean 3.83 to 1.72 s (-55%), median 2.43 to 0.60 s (-75%), requests 10,161 to
  11,262. 32 with the 25 ms added: mean 0.311 to 0.242 s, but median 0.118 to 0.135 s
  (+14%, limit 10%). The prompt handling did not move seed 0 at 128 (2.31 to 2.32 s,
  median 0.61 to 0.62 s): waiting for the GPU dominates there.
- **Follow-up at 32 (chosen after that result; it does not change the verdict).** The 25 ms
  is an estimate, so `protect` runs again on the three seeds with the current prompt
  handling, which also runs the default order's current code for the first time.
  - **Result:** with equal prompt handling the new order is no slower at 32. Seed averages,
    `protect` to `short-first`: mean 0.318 to 0.217 s (-32%), median 0.112 to 0.110 s (-2%), P99
    3.8 to 2.5 s, maximum 8.7 to 10.8 s. The 25 ms was too much: the handling lowers
    `protect`'s median by 7 ms (0.118 to 0.112 s). The user then made
    `short-first` the default (2026-12-31).

### One B300 at 128 to 512 sessions (user, 2026-12-31; frozen before its runs)

Questions: does the version 2 image's B300 stack work on vLLM 0.36.0, how many sessions
does one B300 serve, and should its n-gram table be 4-bit? The adopted stack keeps
the table in BF16 (38 GiB of GPU memory); the H100's 8-bit table is in host memory.

A simulation of the trace (seeds 0-2, no server time) asks for 24-49K new tokens a second at 128
sessions, 72-90K at 256 and 172-180K at 512, against 188K on the 96 trajectories.
Distinct contexts reach 35-49M, 85-94M and 182-190M tokens.

- **Stack check.** From `2.0-rc7`, with this checkout's code: a start from empty caches,
  then two from captured ones with `check.py` against the scores of 2026-12-23
  (`results/qwen4_latency/r4_trace`), and three identical 1M-token prompts. It passes
  if repeats are identical and speed is within 5% of 187.7K tokens/s. Scores of another vLLM
  build may move; the size of the shift is reported.
- **4-bit table.** Same checks. The replay uses it if it is at most 1% slower and scores move by at
  most 0.02 on average (a kernel change that kept ID quality moved them 0.018).
  Shipping it, like the NVFP4 export itself, waits for an ID and OOD run, which needs the user's go-ahead.
- **Replay.** `short-first` at its B300 speed (150K tokens/s), host tier as large as
  `/dev/shm` allows (about 200 GiB) with the SSD tier behind it, seed 0, 600 s a pass: 128, then 256,
  then 512 sessions. More seeds are a later decision.
- **Hypothesis.** 128 and 256 keep up (median below 0.3 s); 512 saturates, since it leaves about 25 ms
  a request.
- **Reading.** A level keeps up if the requests completed reach at least 90% of the simulation's for
  that seed and its median stays under 1 s. Mean, median, P99, maximum and cache hits are reported.
- **Stop.** 512 is skipped if 256 does not keep up. A pass that fails, or never hits
  the prefix cache, stops the runs until it is explained.
- **Result** ([finding](../../../docs/findings/serving/gleipnir2_b300_image.md)): the check
  passes, the 4-bit table meets its rule, 128 and 256 sessions keep up and 512 does not: as expected, its
  requests need more time (49 ms) than it leaves (27 ms). The first 256 pass never started: the stopped server had left
  its host tier in `/dev/shm`, which the replay now clears.

### ID and OOD on the B300's NVFP4 stack (user, 2026-12-31; frozen before its runs)

Does the stack with the 4-bit n-gram table keep seed 2's detection quality? One B300, the
rebuilt export, image `2.0-rc7` with this checkout's code, scored by `score_served.py`
through the image's server: text prompts, one at a time, no prefix caching. The export
must match the hashes of the B300 stack check, and `check.py` its scores.

- **Rule**, as on the H100: ID macro pAUROC@20 of at least 0.9107 (the BF16 merge's 0.9207
  less 0.01) passes, and OOD runs only then. An OOD drop over 0.01 from 0.8994 is a
  quality cost; it selects nothing by itself.
- **BF16 table**, same runs, only if ID fails or OOD shows a cost, to tell the table from the rest.
- **Stop.** After these passes, or on a hash or score mismatch that cannot be explained.
- **Result** ([finding](../../../docs/findings/serving/gleipnir2_b300_quality.md)): ID passes (0.9242);
  OOD drops 0.0114 to 0.8881, a cost. With the BF16 table OOD is 0.8849, so the table is not the cause.

### Projections that keep OOD quality on the B300 (user, 2026-12-31; frozen before its runs)

Is there a faster choice than BF16 for the dense projections that does not cost OOD quality? All
arms are seed 2 with NVFP4 experts and the 4-bit n-gram table, on one B300 and otherwise the
image's stack:

- `fp4`: NVFP4 projections, the stack just measured, as the speed reference of this host;
- `static`: FP8 with a scale per output channel and December's fixed activation ranges;
- `block`: the H100's own FP8 tensors, with activation scales computed per request;
- `bf16`: the projections as trained.

`export_fp8_projections.py` makes both FP8 arms. In December's microbenchmark all projections took
13.3 (NVFP4), 16.6 (static), 20.4 (dynamic) and 20.9 ms (BF16) at 12K tokens.

- **Speed.** `check.py` on the 96 trajectories, text prompts, one start an arm.
- **Order.** An FP8 arm is a candidate only if it is at least 2% faster than `bf16`. Candidates are
  scored fastest first, then `bf16`.
- **Rule**, unchanged: ID of at least 0.9107, then OOD of at least 0.8894 (0.8994 less 0.01). The first arm
  that passes both ends the runs and is proposed for the B200 and B300.
- **Reading.** OOD was used once to find this cost and is used again here to choose among three
  arms, so the chosen arm's OOD is slightly optimistic. No other arm is added after seeing it.
- **Result** ([finding](../../../docs/findings/serving/gleipnir2_b300_quality.md)): `fp4` 170.6K, `block` 155.3K,
  `static` 153.4K, `bf16` 142.2K tokens/s. `block` was scored first and passes (ID 0.9202, OOD 0.8963).

### The same weights on a B200 (user, 2026-12-31; frozen before its runs)

Does the image serve Gleipnir 2 on a B200, which it has never done? One Runpod B200, the `block` checkpoint
above rebuilt and matched to its saved hashes, image `2.0-rc7` with this checkout's code.

- **Starts.** One without compiled B200 kernels, then two from the caches it leaves, each with
  `check.py`, and three 1M-token prompts in the first of the two. It works if the starts succeed and
  scores repeat exactly within and across starts. Speed has no threshold.
- **The two kernels tested only on the B300** (direct sparse attention, fused block selection) are off
  by default on a B200. A fourth and fifth start turn them on (`GLEIPNIR_TRY_SM100=1`). They become
  the B200's default if scores repeat exactly, 96-trajectory speed rises by at least 1%, and scores
  move by at most 0.02 on average.
- **Quality.** Scores are compared with the B300's on the 96 trajectories. ID and OOD are not run: a
  kernel change within 0.02 on average has kept them. A larger shift is reported and left to the user.
- **Not run:** the session replay.
- **Result** ([finding](../../../docs/findings/serving/gleipnir2_b200_image.md)): it works, at 141.7K tokens/s with the
  two kernels off and 147.2K with them on. They pass all three conditions and are now on by default, so
  the `GLEIPNIR_TRY_SM100` switch is gone.

### Three seeds at 64 (user, 2026-12-31; frozen before its runs)

The announcement's table has 32 and 128 sessions; 64 has one seed, with the old order (0.95 s).

- **Arm.** The released image `2.0` as published, `short-first`, 150 GiB of host memory and no SSD,
  as at 32 sessions; 64 sessions, seeds 0-2, 600 s a pass, one H100.
- **Reported, no rule.** Mean, median, P99, maximum and requests for every seed. The table gets the
  average of the seeds' means, whatever it is, like its other rows.
- **Result** (`results/gleipnir2_h100/tracelab/seeds_64/`): mean 0.43 s. Seed 0 with the old order
  took 0.95 s (3,427 requests).

  | Seed | Mean | Median | P99 | Maximum | Requests |
  |---:|---:|---:|---:|---:|---:|
  | 0 | 0.603 s | 0.282 s | 8.2 s | 31.7 s | 3,555 |
  | 1 | 0.325 s | 0.160 s | 2.9 s | 24.6 s | 1,786 |
  | 2 | 0.367 s | 0.158 s | 4.5 s | 17.6 s | 2,824 |
  | Average | 0.432 s | 0.200 s | 5.2 s | 24.6 s | 2,722 |

### Automatic host-memory cache (user, 2026-12-31; frozen before its runs)

Does the cache that `--prefix-caching` now turns on by itself work on a GPU? It uses ordinary
memory (`gleipnir.serving.host_tier`) and all that is free but a reserve. One H100, where the
n-gram table shares host memory: image `2.0` plus the layer that would be published, `--shm-size 16g`.

- **Start.** Twice with the automatic cache, twice with `--kv-offload-gib 0`. Reported: the size
  chosen, the share in huge pages, the time to fill and pin it, the extra startup time, and the
  time `docker stop` takes.
- **Scores.** The 96 trajectories with the cache on and off: identical, all 96. Each arm then
  sends them again (GPU cache), clears the GPU's cache and sends them a third time, which with the
  host cache reads it back: those must equal the second pass's.
- **Replay.** 32 sessions, `short-first`, seed 0, 600 s, automatic size. Host memory still
  available is logged every second.
- **Container limit.** One start with `--memory 120g`: the size must follow the limit, and the
  container must survive the 96 trajectories.
- **Rule.** It replaces image `2.0`, which is only hours old (user, 2026-12-31), if every start works, scores are identical, replay mean latency is
  at most 0.33 s (0.276 s with 150 GiB in `/dev/shm`), nothing is killed for memory, and at least
  5 GiB stay available throughout. Startup has no threshold: a delay above 30 s goes to the user.
- **Stop.** A failed start or a killed container stops the runs until it is explained.
- **Not run:** B200 and B300, whose hosts can have far more memory to fill; the SSD tier, whose
  code is unchanged.
- **Result** ([finding](../../../docs/findings/serving/gleipnir2_tracelab.md)): every condition
  passes, so `2.0` was replaced.

### Context length and request time (user, 2026-12-31; frozen before its run)

In the replay, requests adding 1-4K tokens took about 0.1 s up to 250K tokens of context
and 0.16-0.23 s beyond 262K, but five or fewer sessions reach any range beyond it.
`context_step.py` adds 2,048 tokens to cached prefixes of the same three texts, 100K to
1M tokens long, one request at a time on an idle server (speed only, no quality).

- **Reading.** The stack changes its block selection at 262,144 tokens. It causes a step if
  the median GPU time at 266K exceeds that at 258K by more than 20% in all three texts;
  a smaller difference means the replay's step came from its sessions.
- **Result.** No step: 84.8 ms at 258K and 86.2 ms at 264K, alike in all three texts. The
  time grows evenly, from 68 ms at 100K to 148 ms at 1M (about 9 ms per 100K). Outside
  the engine, a request also spends 24 ms at 100K and 203 ms at 1M before it is
  scheduled and after it is done.
- **Cause and fix.** A profile put that time in loops over the prompt as a Python list
  (JSON parsing, three range checks, copying, hashing), and 42 ms of the 148 ms in
  building M-RoPE positions for the whole prompt. `gleipnir.serving.long_prompts` and
  the endpoint's own parser replace them. Old against new, 2,048 new tokens:

  | Cached context | Total | Before scheduling | After scheduling |
  |---:|---:|---:|---:|
  | 100K | 92 to 78 ms | 23 to 10 | 69 to 68 |
  | 200K | 119 to 93 ms | 40 to 15 | 79 to 78 |
  | 1M | 354 to 201 ms | 207 to 70 | 150 to 131 |

  All 210 scores are identical (the 96 trajectories as ids and as text, and these
  prompts), with the same cache hits. Replays run before this carry the old overhead.
- **C++ parser** (user). What remained was Python objects: reading 1M ids into a list and
  packing them took 48 ms, against 8 ms for `token_ids.cpp`, which writes an int32 array
  that vLLM then keeps. Totals fall further to 73, 85 and 138 ms at 100K, 200K and 1M
  (before scheduling: 6, 8 and 21 ms); the same 210 scores are identical.
- **On the GPU** a trace of these requests shows it busy for 59 of 67 ms, 68 of 76 and 105
  of 133 (100K, 200K, 1M; before the C++ parser). Growing with context: block selection
  (5, 9, 31 ms), attention (12, 15, 21 ms) and decoding the whole NVFP4 cache (1, 3, 13 ms).

```bash
python -m experiments.serving.gleipnir2_h100.tracelab_replay --policy fcfs --image gleipnir-serve:2.0-rc4
```

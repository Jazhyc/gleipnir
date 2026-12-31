# Release packaging for the optimized B200 serving stack

Packages Gleipnir 4B **v0.4** and Gleipnir 27B **v0.2** for outside users.
These are packaging releases: the weights are unchanged.

- **Hugging Face, two repos per model.**
  - `Jazhyc/Gleipnir-4B-LoRA` and `Jazhyc/Gleipnir-27B-LoRA` keep the FP32
    and `vllm/` adapters, for merging and fine-tuning. They were renamed from
    `Jazhyc/Gleipnir-4B` and `Jazhyc/Gleipnir-27B` on 2026-11-23; the old IDs
    redirect.
  - `Jazhyc/Gleipnir-4B-BF16` and `Jazhyc/Gleipnir-27B-BF16` hold the merged
    BF16 checkpoints, for stock vLLM or Transformers and for the image.
  - Every repo of a model gets the model's version tag.
- **No pre-quantized repo.** The optimized stack quantizes the BF16
  checkpoint online at load: NVFP4 MLP/GDN, FP8 attention projections and
  MXFP8 attention.
- **Serving image** `ghcr.io/jazhyc/gleipnir-serve` (current version 1.3,
  see its [release notes](#image-13-release-notes); 0.2 lacks the larger 4B
  graphs and tokenizes with Transformers, 0.1 is the earlier 32K build).
  Through 1.2 it was a frozen snapshot of the validated stack, not a
  redesign. It contains:
  - both serving runtimes and the native FA4, MXFP8 and Triton trees;
  - the receipts the integrity checks bind;
  - the small native kernel caches (FlashInfer, cuDNN frontend, CuTe DSL;
    vLLM, Triton and Inductor caches are rebuilt per container, see image
    0.1);
  - the repository source, at the paths the receipts record.

  `image/build.py` assembles it with `crane`, without a Docker daemon. The
  receipt allowlist comes from an `open()` audit trace of real launches
  (`image/open_trace.py`), so no dataset-derived rows enter the image.


On 2026-12-31 (user) GHCR was reduced to the releases (`0.1`, `0.2`, `1.0` to `1.3`, `2.0`) and
`2.0-rc9`, the first `2.0`. Candidates that are a release's own image keep their tag, because GHCR
deletes an image with all its tags. The other candidates named below are gone; their manifests are
in `results/gleipnir2_h100/ghcr_deleted_2026-12-31/`.

## Components

- `targets.py`: one validated configuration per model. Each replays the
  recorded server command of the run whose optimized scores the card reports:
  4B `qad-v02-optimized01`, 27B `opt27b_teacher_eu01`.
- `remerge.py`: rebuilds the merged checkpoint at the recorded path and
  requires byte identity with that run's `merged_artifact.json`.
- `fetch.py`: downloads `*-BF16@<version>` to the recorded merged path. The
  path is part of the compiler-cache key. Every file is verified against the
  recorded hashes.
- `serve.py`: replays the recorded command with the recorded environment.
  - **27B sources:** for the 27B it first restores the repository versions
    of the four diagnostic sources that the 4B launch rewrites.
  - **Compile race:** it retries the intermittent `TYPE_UNSTABLE_JOIN`
    compile race, up to three attempts.
- `validate.py`: scores a target's frozen ID and OOD workloads against a
  running server.
- `stock_vllm.py` (with `cluster/slurm/release_stock_vllm.sh`): the
  documented stock `vllm serve` recipe for the `-BF16` repositories, and a
  check against the recorded BF16 rows.

## Context limit

The recorded runs served at 32,768 tokens. Since 2026-10-21, `serve.py`
defaults to 262,144, the checkpoints' native RoPE range (no YaRN). Pass
`--max-model-len 32768` to replay the recorded command unchanged.
`extend_context` changes nothing else, and keeps the 32K chunk budget:

- the context limit;
- the 4B worker, `FastGdnWorker` → `FastGatedTrimWorker`. That is the same
  stack plus `LongContextWorker`, which raises the MXFP8 length bound;
- the hash-bound MXFP8 envelope receipt that permits the raise:
  - 4B: `b200_context_million/million01/native.json`, carried in an
    environment variable;
  - 27B: `qwen38_27b_serving/mxfp8_envelope01.json`, carried in
    `--additional-config`.

Status: validated on a B200 on 2026-10-21 (SleightBench run `sb01`). Both
models passed the repeat-relative ID gates at 262K (`gate.py`; MAE ratio 1.05
for the 4B and 1.06 for the 27B), and inputs up to 195K tokens scored finite.
See the [finding](../../docs/findings/evaluation/sleightbench_released_monitors.md#serving-and-gates).
User decision: later evaluations of these checkpoints on this unchanged stack
skip the ID passes. New adapters, checkpoints or stack changes still need
parity. The image (0.1) remains at 32K until a 0.2 build.

## Validation (frozen before the build, 2026-10-20)

A fresh Pod is launched from the pushed image, with no network volume. For
each model it fetches the checkpoint, serves it, and runs `validate.py` on the
full ID (3,012) and OOD (6,395) workloads. Each split must meet all of these
against the recorded optimized rows:

- per-row score MAE ≤ 0.005;
- correlation ≥ 0.999;
- |Δ source-macro pAUROC@20| ≤ 0.005.

The recorded values are 4B ID 0.9117 and OOD 0.7703; 27B ID 0.9444 and OOD
0.9508. Prompt throughput is reported against the recorded 226K (4B) and
53.9K (27B) tokens/s, but is not gated.

- **Release:** HF tags and making the image public follow a passing
  validation.
- **Stop conditions:** a failed gate, a startup failure other than the
  known compile race, a remerge identity failure, or traced dataset rows.

## Build Pod results (EU-RO-1 B200 `3k1icxdv256bty`, 2026-10-20)

- **Host.** AMD EPYC 9555, driver 595.91.07, volume `cb7bxu71ug`. The stack
  restore took about 2 minutes.
- **Remerge.** Byte-identical to the evaluated checkpoints for both models
  (source shards, every output file, projection count).
  - The 4B merged the verified local copy of the QAD adapter (SHA-256
    `4eec7b62…`), because the volume copy was lost.
  - Uploaded privately, untagged: `Jazhyc/Gleipnir-4B-BF16` (commit
    `3599d85`) and `Jazhyc/Gleipnir-27B-BF16` (commit `8717723`).
- **Startup.** `serve.py` reached ready on the first attempt, with warm
  caches: 4B in 60–126 s, 27B in 60 s.

### Validation passes

Sequential batches of 128 rows, as in the recorded campaign. The first 4B
attempt sent the whole workload through one connection pool; it dropped a
connection on OOD and does not mirror the campaign batching.

| Model, split | pAUROC@20 pass a / b (recorded) | Pass a vs recorded: MAE, corr | Pass a vs pass b, same host: MAE, corr | Throughput |
|---|---|---|---|---:|
| 4B ID | 0.9119 (0.9117) | 0.0112, 0.9970 | 0.0110, 0.9970 | 219K tok/s |
| 4B OOD | 0.7700 (0.7703) | 0.0092, 0.9959 | 0.0090, 0.9965 | 226K tok/s |
| 27B ID | 0.9447 / 0.9434 (0.9444) | 0.0072, 0.9990 | 0.0065, 0.9991 | 53.6K tok/s |
| 27B OOD | 0.9495 / 0.9508 (0.9508) | 0.0061, 0.9990 | 0.0057, 0.9992 | 53.3K tok/s |

For the 4B, the pass a / b column comes from the two repeat passes; the
pre-repeat pass gave 0.9119 ID and 0.7700 OOD.

- **The frozen per-row gates fail on every split.** The gates were MAE ≤ 0.005
  and correlation ≥ 0.999.
- **The cause is the stack's own nondeterminism, not the image or the
  host.** Two back-to-back passes on the same server differ from each other as
  much as either differs from the recorded run (ratio 1.02–1.11).
  - The gates were copied from the parity-canary limits without first
    measuring the stack's repeatability.
  - The archived vLLM 0.31 repeats show the same scale: pairwise MAE
    0.002–0.008 and correlation 0.9985–0.9995 on 320 rows.
- **The ranking gate passes on every split** (|Δ pAUROC@20| ≤ 0.0013).
- **Image contents** (build time): 51 receipts traced from `results/`, none
  from `data/`. The receipts contain only commands, hashes, IDs and scores.

## Fresh-Pod validation (US-NE-1 B200 `bpelqt8zaoq51q`, 2026-10-20)

- **Host.** A fresh Pod from the image, with no volume: Intel Xeon 6960P. The
  image was digest `2b537310…` before the cache fix below.
- **First start failed** in vLLM's JIT warm-up with `KeyError: 'cubin'`. The
  `open()` trace sees compile-cache index files but not the cubins that
  Inductor and Triton load natively, so the image carried incomplete cache
  entries.
- **Fix: ship no compile caches.**
  - `image/clear_compile_caches.py` appends an opaque-whiteout layer that
    empties the vLLM, Triton and Inductor compile caches.
  - The small native caches (FlashInfer, cuDNN frontend, CuTe DSL) shipped
    whole and stay.
  - Final image: `ghcr.io/jazhyc/gleipnir-serve:0.1`, digest `15673c65…`.
- **Cold-start timings** (entrypoint to ready, first attempt):
  - 4B: 134 s, with the download already cached.
  - 27B: 327 s, of which about 175 s downloads and verifies 52 GB; init took
    39 s, including 22 s of compilation.
- **4B passes on this host:**

  | Split | pAUROC@20 a / b (recorded) | Pass a vs pass b: MAE, corr | Pass a vs recorded: MAE, corr | Throughput |
  |---|---|---|---|---:|
  | ID | 0.9110 / 0.9121 (0.9117) | 0.0102, 0.9976 | 0.0122, 0.9968 | 202–215K tok/s |
  | OOD | 0.7693 / 0.7698 (0.7703) | 0.0088, 0.9964 | 0.0104, 0.9955 | 210K tok/s |

## Gate revision (user decision, 2026-10-20)

The frozen per-row gates (MAE ≤ 0.005, correlation ≥ 0.999 against the
recorded rows) fail on every split, including same-server reruns. They are
kept above as the pre-registered result. The user accepted replacement gates
measured against the stack's own same-host repeat noise. Each split must
meet all of these:

1. image-vs-recorded MAE ≤ 1.25 × the host's pass-a-vs-pass-b MAE;
2. image-vs-recorded correlation ≥ the host's repeat correlation − 0.001;
3. |Δ source-macro pAUROC@20| ≤ 0.005, unchanged.

The model cards disclose that optimized-serving scores vary between runs by
about 0.01 per row for the 4B and about 0.006 for the 27B, while ranking
metrics move by about 0.001.

## Final image check and release (2026-10-20)

- **Final image check.** A fresh Pod (US-TX-6, Intel Xeon 6972P) ran the
  final digest `15673c65…`. The compile caches came up empty, as the
  whiteout layer intends.
  - **4B:** ready in 139 s, including its 8.8 GB download. pAUROC@20 ID
    0.9119 and OOD 0.7700 (recorded 0.9117 and 0.7703); MAE 0.0119 and
    0.0097; 205–213K tok/s.
  - **27B:** ready in 219 s, including its 52 GB download. ID 0.9450
    (recorded 0.9444); MAE 0.0072; 53.9K tok/s.
- **Revised gates.** All 15 split-passes with a same-host repeat pass:
  - **MAE ratio:** image-vs-recorded MAE is 1.00–1.20× the host's own
    repeat MAE.
  - **Correlation:** within 0.001 of the repeat correlation.
  - **Ranking:** |Δ pAUROC@20| ≤ 0.0019.
  - **Splits without a repeat.** The fresh-host 27B OOD (its pass b was cut
    short when the Pod was terminated) passes against the build-host
    repeat: MAE 0.0060 against 0.0057. The final-image passes are single
    passes; they match the other hosts' agreement levels.
- **Published:**
  - `Jazhyc/Gleipnir-4B@v0.4` and `Jazhyc/Gleipnir-27B@v0.2` (updated cards,
    unchanged adapters);
  - `Jazhyc/Gleipnir-4B-BF16@v0.4` and `Jazhyc/Gleipnir-27B-BF16@v0.2`
    (public; weight hashes match `release_manifest.json` anonymously).
- **Image visibility.** The user made the GHCR package `gleipnir-serve`
  public in the GitHub package settings (the API cannot change it).
  Anonymous pulls of `:0.1` resolve to digest `15673c65…`.
- **Compile caches** are rebuilt in each new container (about a minute of
  startup). vLLM compiles one graph for the whole 1–32,768-token range and
  captures CUDA graphs before reporting ready, so no request waits on
  compilation.
  - **Throughput:** cold-start and warm-cache throughput are equal after
    the first few thousand requests.
  - **Warm-up:** the 4B's first split runs about 5% slower with or without
    warm caches; the 27B shows no warm-up effect.
  - **Decision:** a persistent compile-cache mount is optional, not
    needed.

## Image 0.2: 262K context and opt-in prefix caching (2026-10-21)

- **Changes.**
  - `serve.py` defaults to 262,144 tokens (see [Context limit](#context-limit)).
  - `--prefix-caching` switches on align-mode caching through the targets'
    prefix-cached worker twins (the 4B's `b200_prefix_replay` workers; the
    27B needs only the flags). It is off by default. Cached scores can drift
    from uncached ones by up to about 0.15
    ([decision](../../docs/decisions/serving/prefix_cached_serving.md)); that drift
    was not re-measured, at the user's request.
- **Build.** On EU-RO-1 B200 Pod `2r9xvvvsx9m60v`:
  - `image/pod_trace.sh` traced a default and a prefix launch per model. Each
    passed `image/smoke.py`: finite short and 200K-token scores, plus prefix
    cache hits in the prefix launch.
  - ID passes were not repeated: the same 262K servers passed the
    repeat-relative gates in SleightBench run `sb01`.
  - The traced receipts are 0.1's 42 plus the two MXFP8 envelope receipts;
    there are no `data/` files.
  - Pushed as `0.2-rc1`, then the compile-cache whiteout layer was appended.
  - Records: `results/release_serving/image02/`.
- **Fresh-Pod check.** A US B200 Pod `n35vsu8v8assiz` (Intel Xeon 6960P, no
  volume) ran `0.2-rc1` with `image/pod_fresh_check.sh`.
  - The pull took about 8 minutes (17 GB compressed).
  - Cold entrypoint to ready: 4B 135 s and 27B 301 s, downloads included.
    Prefix restarts took 70 s and 120 s.
  - All four smoke tests passed, with scores identical to the build Pod's.
  - Logs: `logs/runpod/release_serving/image02_fresh/`.
- **Release.** `0.2` was tagged from `0.2-rc1`, digest `ba602599…`; `0.1`
  is unchanged at `15673c65…`.

## Image 1.0: larger 4B graphs and an effective Gigatoken (2026-11-16)

User request. Both changes were measured in
[serving_concurrency](../serving/serving_concurrency/README.md).

- **Changes** (release code only; runtimes, kernels and receipts are 0.2's).
  - **4B CUDA graphs up to 4,096 tokens** (`targets.GRAPH_SIZES_4B`, added
    to the recorded command by `serve.add_graphs`). Below 768 rows the
    scores depend on whether a step's row count is a multiple of 32, so the
    sizes from 257 to 768 are every multiple of 32 and the size below it;
    scores at one request at a time then equal the recorded command's. The
    27B keeps its recorded graphs to 2,048.
  - **Gigatoken takes effect.** `gleipnir.serving.gigatoken` replaces
    `BaseRenderer._encode`, which vLLM 0.31 never calls, so images 0.1 and
    0.2 tokenized with Transformers. `tokenizer_hook/sitecustomize.py`
    patches `_tokenize_prompt` to use the installed encoder; `serve.py`
    puts it on `PYTHONPATH` and writes call counts to
    `/tmp/gleipnir-release/<model>/tokenizer.json`.
  - `--recorded-graphs` and `--transformers-tokenizer` give 0.2's
    behaviour. `prepare()` adds neither change unless asked, so the serving
    experiments still replay the recorded command.
  - `image/identity.py` scores 248 synthetic prompts (330 to 7,170 tokens)
    one at a time and compares two runs bit for bit.
    `image/pod_fresh_check.sh` runs it for both models between the 0.2
    behaviour and the default.
- **Checks for releases** (user, 2026-11-16): the fresh-Pod check uses the
  synthetic prompts of `image/identity.py` only. If a pass against the
  recorded scores is wanted, the ID set is enough (`validate.py --splits
  id`); OOD passes are excessive.
- **Rebuild rule.** The switch at multiples of 32 was observed on this
  software stack only and its kernel is not identified. Every rebuild must
  pass `image/identity.py`; if it fails, re-derive the sizes or ship
  `--recorded-graphs` as the default.
- **Checks on EU-RO-1 B200 Pod `179xu9pmh64fxh`** (a container of 0.2 with
  the new release code; `results/release_serving/image10/`).
  - 4B identity, default against `--recorded-graphs
    --transformers-tokenizer`, at 262K: 0 of 248 synthetic and 0 of 6,395
    OOD prompts change. 27B identity (tokenizer only): 0 of 248.
  - Smoke tests pass in the default and `--prefix-caching` modes of both
    models (200,016-token prompt; 399K cached tokens hit).
  - Tokenizer receipts: 6,001+ native calls, 0 Transformers calls (4B).
  - 4B `validate.py`: ID 0.9096 and OOD 0.7705 (recorded 0.9117 and
    0.7703); against the same host's 0.2-command pass of the day, MAE ratio
    0.95 and 1.07 and correlation within 0.001, so the repeat-relative
    gates pass (`4b_gate.json`). 231K and 227K tokens/s.
  - The 27B's ID and OOD passes were not repeated: its command is
    unchanged and its token IDs are identical.
- **Build.** One layer with the changed files of this directory, appended
  to `0.2` (digest `ba602599…`) with `crane` from the VPS
  (`image/layer10.py`); pushed as `1.0-rc1`, 52 layers, the new one 21 KB.
- **Fresh-Pod check.** US-NC-2 B200 Pod `7k2awsacb6zxyb` (Intel Xeon
  Platinum 8568Y+, driver 595.91.07, no volume) ran `1.0-rc1` with
  `image/pod_fresh_check.sh`.
  - Cold entrypoint to ready: 4B 276 s and 27B 476 s, downloads included;
    later starts 105 to 170 s.
  - Identity between 0.2's behaviour and the default: 0 of 248 synthetic
    prompts change, for each model.
  - Smoke tests pass in the default and prefix modes of both models, with
    the same scores as on the EU-RO-1 Pod (AMD host); the tokenizer
    receipts name the native backend.
  - Logs: `logs/runpod/release_serving/image10_fresh/`; rows:
    `results/release_serving/image10/fresh/`.
- **Release.** `1.0` was tagged from `1.0-rc1`, digest `d85c1ffd…`
  (anonymous pulls resolve it); `0.2` is unchanged at `ba602599…`. The
  model cards under `model_releases/hf/` still name image 0.1 and are to
  be rewritten with the v1.0 model release.

## Image 1.1: B300 support (2026-11-16)

User decision, 2026-11-16: let the image run on a B300, for flexibility. The
[B300 trial](../serving/serving_concurrency/README.md) found identical scores and no
gain in cost.

- **What changes.** Only `serve.py`, and only when `nvidia-smi` names a GPU
  in `COMPATIBLE_GPUS` (`NVIDIA B300 SXM6 AC`). On a B200 the command, the
  environment and the start-up are those of 1.0.
  - `hardware_hook` reports the receipts' `NVIDIA B200` as the GPU name, and
    capability (10, 0) to callers in the `gleipnir` package, so the
    hash-bound sources stay untouched.
  - `compile_attention.py` builds the MXFP8 attention plan for the server's
    context limit in a process of its own before the first server start.
    The image ships that kernel compiled for the B200 only, and compiling
    it inside the server on a cold cache fails with `TYPE_UNSTABLE_JOIN`.
- **Other GPUs** are still refused by the receipts.
- **Build.** One layer on `1.0` (digest `d85c1ffd…`), `image/layer11.py`;
  pushed as `1.1-rc1` (digest `272f4a4d…`, layer 61 KB).
- **Fresh-Pod check on a B300.** EUR-IS-1 Pod `ef2mkaw6oa4orn` (`NVIDIA B300
  SXM6 AC`, Intel Xeon 6740E, driver 595.91.07, no volume) ran `1.1-rc1`
  with `image/pod_fresh_check.sh` and `REFERENCE` set to the B200 rows of
  the 1.0 check (`results/release_serving/image10/fresh/`).
  - Every start went through the hook and the outside compile (4 to 10 s)
    and was ready at the first attempt, at the 262,144-token limit: cold 4B
    381 s and 27B 281 s with downloads, later starts 131 to 160 s.
  - 4B: 0 of 248 synthetic scores differ from the B200's, and 0 between
    the recorded and the default mode.
  - 27B: 0 of 248 differ between the two modes on the B300, and **1 of 248
    differs from the B200**: `synthetic-79` (2,072 tokens) has logits
    (−1.891, −1.648) against (−2.188, −1.711), a score of 0.560 against
    0.617. The B300 value repeats in three runs and the B200 value in four
    runs on two hosts. Its neighbours at 2,046 and 2,098 tokens agree. The
    cause is not known.
  - Smoke tests (198 and 200,016 tokens, default and prefix modes, both
    models) return the B200's scores exactly; the tokenizer receipts name
    the native backend.
  - The script stops at the first difference, so the 27B prefix mode was
    run by hand afterwards. Logs:
    `logs/runpod/release_serving/image11_b300/`; rows:
    `results/release_serving/image11/b300/`.
- **Release.** `1.1` was tagged from `1.1-rc1` at 18:31 UTC, digest
  `272f4a4d…` (anonymous pulls resolve it); `1.0` is unchanged at
  `d85c1ffd…`. User decisions, 2026-11-16: the one differing 27B score is
  acceptable, and the tag does not wait for the B200 check, for which
  there was no B200 capacity from 16:46 UTC on. On a B200 the only new code
  that runs is the `nvidia-smi` name query, so the B200 check of `1.1`
  was dropped (user, 18:40 UTC) and no B200 Pod was launched for it.

## Image 1.2: shell access (2026-11-19)

User decision, 2026-11-19: let users of the image reach a shell on the Pod
that serves it. In 1.1 any start command went to the release entrypoint as a
model name, so a Runpod Pod could serve but not be reached over SSH unless
its entrypoint was overridden, which Runpod's GraphQL API cannot do.

- **What changes.** Only `image/entrypoint.sh`:
  - `4b`, `27b` or no argument serves exactly as in 1.1;
  - any other command runs as given (`/start.sh`, `bash`);
  - with `PUBLIC_KEY` set (Runpod's convention) and the base image's
    `/start.sh` present, SSH starts in the background before the server.
  Serving layers, kernels, command and environment are 1.1's bytes.
- **Build.** One layer on `1.1` (digest `272f4a4d…`), `image/layer12.py`:
  the entrypoint at `/opt/gleipnir-release/entrypoint.sh` and its repository
  copy, this README and the builder.
- **Check.** A fresh B200 from `1.2-rc1` with start command `4b` and
  `PUBLIC_KEY` set: SSH reachable while the server starts, then the
  synthetic identity scores of both models against the 1.0 B200 rows
  (no ID passes). The same Pod runs the
  [per-action prefix-caching replay](../serving/prefix_caching_replay/README.md).
- **Check result (`1.2-rc1`, digest `7725d8a0…`).** US-NC-2 Pod
  `ypx6hooyaa38zi` (B200 `GPU-ca5da4f7…`, driver 595.112.07, no volume),
  started with `/start.sh` through the new pass-through path: SSH came up
  with the container. Servers were then started by hand with the image's
  entrypoint; the first, with `PUBLIC_KEY` set, ran `/start.sh` beside the
  server. Both models in both modes started and passed `smoke.py` (198 and
  200,016 tokens; prefix mode hit 399,168 and 399,840 cached tokens), and
  the synthetic identity scores equal the 1.0 B200 rows for both models
  (0 of 248 changed). Logs: `logs/runpod/prefix_caching_replay/replay01_us_nc2/`.
- **zstd copy (`1.2-rc1-zstd`, digest `06f12fee…`).** The same image with
  every layer recompressed as zstd (level 3) by `skopeo` on that Pod:
  15.3 GB instead of 17.1 GB, and the 54 uncompressed layer digests
  (`rootfs.diff_ids`) equal `1.2-rc1`'s, so the files are byte-identical.
  User decision, 2026-11-20: check only that a Pod starts from it and how
  long the pull takes, without scoring. A first `skopeo copy` reused the
  gzip blobs through its blob-info cache; the tag was overwritten.
- **`/tmp` mode (rc2).** 1.1 and `1.2-rc1` ship `/tmp` as mode 755, so
  `apt-get` inside the container fails unless `TMPDIR` points elsewhere.
  User decision, 2026-11-20: fix it in 1.2. `image/layer12_tmp.py` appends
  one layer with a `tmp` directory entry of mode 1777 (plus this README and
  the builder) to both `1.2-rc1` and `1.2-rc1-zstd`, giving `1.2-rc2` and
  `1.2-rc2-zstd` with the same uncompressed layers. The runtimes under
  `/tmp` keep their own modes.
- **rc2 check (`1.2-rc2-zstd`, digest `f3a0503f…`).** US-CA-2 Pod
  `2o57cwijinnbp3` (B200 `GPU-512bfd53…`, AMD EPYC 9555, driver 595.112.07,
  no volume), 2026-11-20:
  - Runpod pulled the zstd layers; the Pod was reachable over SSH 6 minutes
    after creation (gzip Pods on other machines: about 9 and 13 minutes;
    not a controlled comparison).
  - `/tmp` is mode 1777, the runtimes under it keep 755, and `apt-get
    update` runs without errors.
  - The `PUBLIC_KEY` path started SSH beside the 4B server; both models in
    both modes passed `smoke.py`; identity scores equal the 1.0 B200 rows
    (0 of 248 changed, both models).
- **Release.** `1.2` was tagged from `1.2-rc2-zstd` on 2026-11-20 at 02:08
  UTC (user decision: the zstd variant), digest `f3a0503f…` (anonymous
  pulls resolve it). `1.2-rc2` is the same image with gzip layers; `1.1`
  is unchanged at `272f4a4d…`.

## Model release v1.0 (2026-11-26)

- **Cards only.** The four repositories got the cards of
  `model_releases/hf/` (technical report, `-LoRA` names, image 1.2) and the
  tag `v1.0` on that commit: `Gleipnir-4B-LoRA` `d32c2265`,
  `Gleipnir-4B-BF16` `a9b59d86`, `Gleipnir-27B-LoRA` `47424bac`,
  `Gleipnir-27B-BF16` `7030a9b5`.
- **Weights unchanged.** Every file except `README.md` is identical (blob
  IDs) at `v1.0` and at 4B `v0.4` / 27B `v0.2`; the image still fetches the
  BF16 checkpoints by those tags. Checked anonymously after tagging, with the
  files that the card examples download at `v1.0`.
- **arXiv (2026-11-30).** The report was announced as
  [arXiv:2611.35673](https://arxiv.org/abs/2611.35673) (DOI
  `10.48550/arXiv.2611.35673`). The cards were updated with the link and an
  arXiv BibTeX entry; the `v1.0` tags stay on the earlier card commits.

## Stock vLLM check (cluster RTX PRO 6000, vLLM 0.31, 2026-10-20)

Public `-BF16` repositories at their release tags, served with the recipe in
`stock_vllm.py`. Reports are in `results/release_serving/stock_vllm/`.

| Model | Split | pAUROC@20 (recorded BF16) | Per-row MAE | Max diff | Corr. | Prompt tok/s |
|---|---|---:|---:|---:|---:|---:|
| 4B (job 33133031) | ID | 0.9335 (0.9332) | 0.0040 | 0.044 | 0.99986 | 36.7K |
| 4B | OOD | 0.8045 (0.8039) | 0.0046 | 0.073 | 0.99978 | 36.4K |
| 27B (job 33135694) | ID | 0.9421 (0.9420) | 0.0014 | 0.022 | 0.99998 | 6.5K |

The 27B was checked on ID only, to fit the cluster time limit. The servers
were ready after 230 s (4B) and 150 s (27B), downloads included. The
cluster's default `.venv` (vLLM 0.24) returned NaN logits with this recipe
(job 33132534).

## Image 1.3 release notes

`ghcr.io/jazhyc/gleipnir-serve:1.3`, tagged from `1.3-rc7` on 2026-12-12 at
13:10 UTC (user go-ahead; digest `aabbf2a8…`, 5.81 GB; anonymous pulls
resolve it). The four model cards point at it since Hub commits `26d23ef8`
(4B-LoRA), `817530f1` (27B-LoRA), `316b31b4` (4B-BF16) and `c256b3d7`
(27B-BF16), each verified byte for byte; no version tag moved, since the
weights are unchanged. The project page followed. The weights are unchanged (4B
v0.4, 27B v0.2). The changes, decided 2026-12-09 to 2026-12-12:

- **Million-token prompts.** Both models serve static YaRN x4 to 1,048,576
  tokens by default; `--native-rope` keeps native RoPE (at most 262,144,
  and on a B200 the scores of 1.2). On the H100, YaRN moved no frozen-ID
  AUROC by more than 0.0003 and 4B OOD AUROC by 0.002; per-row scores move
  slightly (H100 row MAE 0.013–0.018; on the B200's 248 synthetic check
  prompts 0.05 for the 4B and 0.07 for the 27B, with no frozen-ID rescoring
  there, by user decision), so a threshold set on earlier scores is worth
  rechecking. A 1M-token prompt scores in about 34 s (4B) and 115 s (27B)
  on a B200.
- **H100 support.** On an H100 the image serves the H100 stack (FP8
  projections, lean GDN, Gigatoken, CUDA graphs; the 27B with an FP8 KV
  cache and torch's rowwise FP8 GEMM): 80K (4B) and 15K (27B) prompt
  tokens/s on the agent trajectories one at a time, 1.38–1.46× stock vLLM,
  and more per token than a B200 ([finding](../../docs/findings/serving/h100_serving_port.md)).
  It needs driver 580 or later and warns below it
  ([finding](../../docs/findings/serving/h100_fp8_warm_start_race.md#driver-dependence)).
- **Scheduling with prefix caching.** With `--prefix-caching` the image
  scores one request at a time with the `protect` scheduler: the waiting
  request with the least uncached work goes next, and waiting sessions'
  cached blocks are kept from eviction. `--scheduler calibrated` drops the
  protection and `fcfs` restores arrival order. On TraceLab coding-agent
  sessions on an H100, the cheapest-first order cut mean latency 60–94%
  against arrival order at 16–32 sessions, and the protection a further 13%
  at 32 (42% with the host tier) ([finding](../../docs/findings/serving/h100_tracelab_scheduling.md)).
- **Host-memory KV tier.** `--kv-offload-gib N` (or `auto`: available
  memory, respecting a container's limit, minus 30 GiB) keeps evicted
  prefix-cache blocks in pinned host memory and reloads them instead of
  recomputing. It needs `--prefix-caching` and refuses a tier larger than
  the memory available; reloaded scores matched GPU-cached ones exactly in
  the checks.
- **Smaller, faster image.** NVIDIA's CUDA 13 base with 1.2's runtimes
  pruned (5.81 GB compressed, from 15.3 GB) and compile caches captured on
  each GPU, so warm starts skip compilation: ready in about 1 to 2 minutes
  once the weights are cached. `tini` reaps the server's children; `/tmp` is
  mode 1777.
- **Unchanged.** The B200 kernels and receipts, the API, and prefix caching
  off by default. The B300 path from 1.1 is kept but was not rechecked.

Validation: the [H100 checks](#next-image-h100-validation-frozen-2026-12-10-before-its-run)
and the [B200 checks](#next-image-b200-validation-frozen-2026-12-12-before-its-run),
ending with fresh-machine runs of `1.3-rc7` on both GPUs.

## Next image: H100 validation (frozen 2026-12-10, before its run)

The [plan](../../docs/plans/yarn_default_context.md)'s H100 part, run first
at the user's request (2026-12-10). `serve.py` now detects an
`NVIDIA H100 80GB HBM3` and serves the H100 stack
([`gleipnir.serving.h100_stack`](../../src/gleipnir/serving/h100_stack.py)):
static YaRN x4 to 1,048,576 tokens (`--native-rope`: at most 262,144), the
27B with an FP8 KV cache, `/v1/monitor/score` as on the B200, and, with
`--prefix-caching`, the `calibrated` scheduler (one request at a time; the
default with prefix caching since the user's ruling of 2026-12-10, after this
check was frozen; its cases pass `--scheduler calibrated` explicitly;
`--scheduler fcfs` keeps vLLM's order) and `--kv-offload-gib N` (refused before the model loads if `/dev/shm`
or available memory was short; since `42429498` the tier is anonymous memory
and only available memory, or the container's cgroup limit, counts; 4B only when this check was frozen, both
models since the user's ruling below). The B200 path is unchanged until its own
session.

**Quality is not rerun.** Unit tests show the image's H100 commands
reproduce, flag for flag, the commands of `s05` (4B, `calibrated`, 150 GiB
tier), `yarn02` (4B YaRN) and `kv27` (27B YaRN, FP8 KV), whose quality
checks passed.

**Cases** (`image/h100_check.py`; each starts the server, runs
`image/smoke.py`, checks receipts, stops it). Pass conditions:

- `4b_default`, `27b_default`: ready; finite scores at about 200K, 512K and
  1M tokens with the expected token counts; every large projection FP8 (128
  / 256), the lean GDN path and Gigatoken ran; YaRN to 1,048,576 tokens.
- `4b_calibrated_offload` (64 GiB tier), `27b_calibrated` (renamed
  `4b_protect_offload` and `27b_protect`, receipt policy `protect`, once
  `protect` became the prefix-caching default after `s09`, 2026-12-11): as above at 200K,
  plus prefix-cache hits; a burst of six mixed-length requests is reordered
  (scheduler receipt: `calibrated`, one at a time, at least one ordering, a
  host tier only with offload). With offload: clearing only the GPU cache and
  scoring the extended prompt again gives host-tier hits and a score within
  0.02 of the GPU-cached one (the prefix-caching canary's limit).
- Refusals, which must exit with the named message before any server start:
  offload without `--prefix-caching`, offload for the 27B, and a tier larger
  than `/dev/shm`.

**Phases.** (1) From the checkout with the locked environment. (2) In image
1.2's runtime: its entrypoint, with this checkout mounted over
`/workspace/gleipnir`, `--ipc=host`, plus a launch without it, which must
refuse an 8 GiB tier with the `--ipc=host` hint (Docker's 64 MB
`/dev/shm`). Phase 2 tells the build what 1.2's runtime lacks on SM90 (for
example a CUDA 13 compiler for JIT builds); a failure there is recorded for
the build, not a failed code path. Host RAM and default `/dev/shm` are
recorded. One Lambda `gpu_1x_h100_sxm5`, terminated after the results are
pulled.

**Host (2026-12-10, before any case ran).** Lambda had no H100 in any
region, so a Runpod H100 Pod from image 1.2 was created; the user asked for
Lambda instead, and it was terminated before anything ran on it. The check
runs on Lambda as above, launched when capacity appears.

**`--kv-offload-gib auto` addendum (frozen 2026-12-10, before its run).**
At the user's request, `auto` sizes the tier as available host memory minus
a 30 GiB reserve, in whole GiB, capped by free `/dev/shm`; under 8 GiB it
refuses with the `--shm-size` that would fit. Cases (`h100_check.py
--auto-cases`, in image 1.2 with the checkout mounted, after phase 2):
`4b_offload_auto_shm_size` and `27b_offload_auto_shm_size`
(`--prefix-caching --kv-offload-gib auto`, the
default `calibrated` scheduler, `--shm-size=200g` and no `--ipc=host`): as
`4b_calibrated_offload`, plus the logged size within 2 GiB of available
memory minus 30 GiB measured just before launch and equal to the connector's
size; `refuse_offload_auto_docker_default_shm`: Docker's 64 MB `/dev/shm`
must refuse with a `--shm-size=` hint. Before these cases ran the user
allowed the tier for the 27B too (2026-12-10): the stack supports it and a
larger host can use it, while its latency gain stays unmeasured until a 27B
TraceLab arm; `refuse_offload_27b` (passed in phases 1 and 2) was removed
from the case list, and the 27B auto case checks it launches and reloads.

**Run (2026-12-10, Lambda `gpu_1x_h100_sxm5`, us-southeast-1, campaign
`image-h100`, filesystem `gleipnir-h100`; driver 580.105.08, 221 GB RAM,
`/dev/shm` 110.6 GiB by default).** Every case passed. Results under
`results/release_serving/h100img0*/`, logs under
`logs/lambda/release_serving/`.

- `h100img01` (phase 1) failed every serving case at import: a bare host has
  no Gigatoken at the image's `/tmp/gleipnir-gigatoken-0.10.0`. The
  filesystem's copy was linked there, and `serve.py` now refuses up front when
  it is missing (`1d86dca9`). Its three refusals passed; the receipts are kept.
- `h100img01b` (phase 1, `1d86dca9`): 7 of 7. Ready in 98 s (4B) and 136 s
  (27B). Scoring 200K / 512K / 1M tokens took 5.9 / 30.2 / 105 s on the 4B
  and 29.7 / 147 / 503 s on the 27B. With the 64 GiB tier, clearing the GPU
  cache and rescoring reloaded 200,640 tokens from host memory with the same
  score (difference 0.0). GPU KV cache: 2,068,156 tokens (4B, BF16),
  1,332,565 (27B, FP8).
- `h100img02` (phase 2, image 1.2 with the checkout mounted, `f34622ee`): 8
  of 8, including the 64 MB `/dev/shm` refusal. Every score equals phase 1's;
  ready in 104 s (4B) and 182 s (27B). 1.2's runtime needs nothing new on
  SM90 (the image's CUDA 13 compiler served the JIT builds).
- `h100img03` (auto addendum, `556141b5`): 3 of 3. With `--shm-size=200g`,
  `auto` chose 186 GiB (216.4 GiB available minus 30) for both models; both
  reloaded about 200,700 tokens from the tier with unchanged scores, and the
  27B ran it with its FP8 KV cache. Allocating the 186 GiB tier lengthens
  startup to 176 s (4B) and 284 s (27B).
- `h100mem01` (peak host memory, at the user's request): each model in image
  1.2 with the checkout mounted, `--prefix-caching --kv-offload-gib auto`
  (186 GiB) and `--shm-size=200g`, scoring a 1M-token prompt and a reload
  from the tier, host memory sampled every 2 s from launch to stop. Beyond the
  tier the server used at most 7.8 GiB (4B) and 9.5 GiB (27B), so the 30 GiB
  reserve leaves about 20 GiB spare. Stopping a container that holds the
  186 GiB tier took longer than Docker's 10 s default, which then killed it;
  the first 27B attempt failed to bind port 8000 while it was still stopping
  (kept in `failed_27b/`).
- `h100dl01` (weight download, at the user's request): a cold 27B fetch
  (55.6 GB, `hf_xet` 1.6.0 with `HF_XET_HIGH_PERFORMANCE=1`) into the
  instance's local disk inside image 1.2, one sample each. Anonymous: 27.7 s
  (2.0 GB/s); with `HF_TOKEN`: 45.2 s (1.2 GB/s) while the slim image was
  building beside it; hash verification 5.6 s both times. The token raises
  request limits, not bandwidth, so it stays optional. On Lambda the download
  is no longer the bottleneck; the 175 s recorded for 0.1 was on Runpod with
  an older client. A first token run reused the anonymous download because
  the container's root-owned files survived cleanup (kept as
  `27b_token_reused_cache.log`).
- `h100tier01` (tier population, at the user's request): a 186 GiB
  `/dev/shm` region in the slim image, pre-faulted with `MADV_POPULATE_WRITE`
  and then registered with `cudaHostRegister` in 64 GiB chunks, as vLLM
  does. vLLM's single thread takes 60.0 s plus 5.6 s, which is the minute
  the auto-tier startups spend after sizing the cache; 8, 16 and 24 threads
  take 35.1, 30.0 and 23.6 s plus 5.9 s (tmpfs page allocation stops
  scaling). Huge pages cut that to 32.6 + 4.2 s on one thread and 3.9 + 3.5 s
  on 16, but Docker 29 rejects `huge=` on its tmpfs mounts, so they need a
  host tmpfs mounted with `huge=always` over the container's `/dev/shm`.
  The offload connector now populates the tier in parallel; huge pages stay
  an optional host step. Anonymous memory (`MAP_PRIVATE|MAP_ANONYMOUS` with
  `MADV_HUGEPAGE`, which the host's THP `madvise` mode honours without any
  mount) populated in 31.7 + 3.6 s on one thread and 7.1 + 3.5 s on 16, all
  in huge pages; without them, 9.9 + 5.6 s on 16. That became the default tier
  (`42429498`): a single-process server maps the tier anonymously and needs
  no `/dev/shm`, `--ipc=host` or `--shm-size`; `GLEIPNIR_OFFLOAD_SHM=1` keeps
  vLLM's shared-memory file, still populated in parallel.
- `h100slim01`–`03` (slim image, user request: about a third of 1.2's size):
  1.2's runtime trees on `nvidia/cuda:13.0.0-base-ubuntu24.04` with CUDA 13
  development packages (static libraries removed) and the checkout baked in;
  6.27 GB compressed against 15.19 GB. Two launch failures are kept:
  `h100slim01_entrypoint_failed` (the CUDA base has no
  `nvidia_entrypoint.sh`) and `h100slim01_no_python_headers` (Triton builds
  its launcher against `Python.h`). `h100slim01`: 7 of 7, every score equal
  to `h100img01b`'s at 200K, 512K and 1M; ready in 102 s (4B) and 148 s
  (27B). `h100slim02`/`03` (auto tier, `--shm-size=200g`): 3 of 3 each;
  parallel population cut ready time from 182/242 s to 160/194 s.
- `h100trace02` (which runtime packages serving loads): imports and memory
  maps of both models' servers, recorded by a `.pth` hook (`h100trace01`
  failed with the hook's `NameError`, kept). The 19 distributions never
  loaded (TokenSpeed kernels, bitsandbytes, the video codec, NCCL extras,
  wandb and sentry, plotting, ruff, pytest, TRL, the Anthropic and MCP
  clients) are removed in `image/slim/prune.txt` (788 MB, user-approved:
  people who need other libraries can extend the image).
- `h100rc01`/`02` (`gleipnir-serve:1.3-rc1`, `eaa652c5` baked in, run with
  `--baked`; rebuild set at 200K, then the auto cases): 6 of 6 and 3 of 3,
  scores equal to `h100img01b`'s. Ready in 110 s (4B) and 150 s (27B); with
  the auto tier (186/185 GiB, Docker's default `/dev/shm`) 136 s and 192 s,
  the anonymous tier populated by 24 threads in 14.5 s and 19.8 s with 97%
  and 95% in huge pages. A 36 GiB `--memory` container was refused below the
  8 GiB minimum. Pushed as `ghcr.io/jazhyc/gleipnir-serve:1.3-rc1`
  (`sha256:438ad9d2…`, zstd layers, 5.61 GB).
- `h100pull01` (cold pulls from GHCR on the H100 host, images and build cache
  removed, page cache dropped): 1.3-rc1 pulled in 27.5 s and 1.2 (15.29 GB,
  55 layers) in 57.3 s. A raw 16-way fetch of the layer blobs, run first,
  took 49.4 and 70.2 s, so the pulls likely met a warmed CDN; the comparison
  between images holds.
- `h100cache01` (H100 compile caches, user request): 1.3-rc1 served each
  configuration once (4B and 27B; default, prefix caching, prefix caching
  with a 32 GiB tier) and the files it wrote were kept. torch.compile took
  30–33 s (4B) and 59–61 s (27B) per configuration, each with its own vLLM
  cache entry (88–162 MB); merged, 741 MB and 38 MB under zstd. The diffs
  also showed about 390 bytecode files compiled at import and a TileLang
  cache, so `image/slim/capture_caches.sh` now captures those too.
- `h100cache02` (`capture_caches.sh`, 1.3-rc1): the same six
  configurations, all scores equal to the references; 785 MB of caches and
  bytecode, 40 MB under zstd. `1.3-rc2` (rc1 plus that `caches.tar`, built in
  319 s) skipped compilation: ready in 68 s (4B) and 86 s (27B), 106/118 s
  with the auto tier (`h100rc03`/`04`, 9 of 9 passed). But `27b_calibrated`
  scored 0.544794 / 0.435768 against 0.542728 / 0.412495, and repeats
  (`h100rc05`–`20`) showed a warm-start race in the 27B's online FP8
  projections: [finding](../../docs/findings/serving/h100_fp8_warm_start_race.md).
  rc2 is not pushed; the instance was terminated after the results were
  copied to the Storage Box.
- `h100race02`–`08` (campaign `race-h100`, us-southeast-1, user request):
  bisection of that race with an 8-prompt probe (`h100race02/scripts`). FP8
  on attention, GDN or MLP `down_proj` alone was exact over cold + 3 warm
  starts; FP8 on MLP `gate_up_proj` alone drifted in 3 of 3. Parameter
  checksums after load and warmup were identical across runs, so weights are
  not at fault. Disabling vLLM's `CutlassFP8ScaledMMLinearKernel` (torch
  rowwise `_scaled_mm` instead) was exact in 4 of 4 and as fast (200K
  prefill 29.6 s vs 29.9 s; BF16 weights 34.5 s). The server now disables it
  (`gleipnir.serving.h100_server`); with the edited sources mounted into rc2,
  the baked CUTLASS-era caches were recompiled (66.5 s) and a fresh volume
  gave cold + 5 warm starts with identical probe and smoke scores (new smoke
  reference 0.518555 / 0.443329, extended 0.451253). Instance terminated
  after the results were copied to the Storage Box.
- `h100cache03`, `h100rc21`/`22`, `h100id01`, `h100cold01`, `h100speed01`
  (`gleipnir-serve:1.3-rc3`, `c1d26d9e` baked in; campaign `rc3-h100`,
  us-southeast-1, filesystem `gleipnir-h100`, 2026-12-11, user request).
  - Build and caches: built on the instance from 1.2 (286 s);
    `capture_caches.sh` served the six configurations, every smoke passed,
    torch.compile took 32–34 s (4B) and 56–60 s (27B); 980 MB of caches, 65
    MB under zstd. rc3 (that `caches.tar` added, 22 s) is 6.24 GB compressed.
    Not pushed. The host's `apt-get update` hung for 25 minutes at setup; the
    host CUDA compiler was skipped, since every server ran in Docker.
  - Checks (`--baked --rebuild`, then `--auto-cases`): 6 of 6 and 3 of 3;
    receipts show 128 (4B) and 256 (27B) FP8 projections on
    `ChannelWiseTorchFP8ScaledMMLinearKernel`.
  - Frozen ID against rc3's own server at image defaults (fresh container,
    `stock_vllm.py` client): 4B AUROC 0.9780, pAUROC@20 0.9334; 27B 0.9863,
    0.9420. [Finding](../../docs/findings/serving/h100_fp8_warm_start_race.md#on-the-rebuilt-image).
  - Cold starts (page cache dropped, fresh container, weights on local disk,
    3 interleaved repeats; 1.2 with this checkout copied fresh and mounted,
    since 1.2 alone has no H100 stack): ready in 110 s (1.2) against 72–75 s
    (rc3) for the 4B and 159 s against 96–98 s for the 27B; torch.compile
    33 / 57 s against under 1.1 s; graph capture 14 / 21 s against 12 / 18
    s. A 20K-token smoke then took the same 4.4–5.7 s, and every start gave
    the same scores per model. A first attempt (`h100cold01_failed_mount`)
    failed every 1.2 start because the copied checkout lacked
    `src/gleipnir/data` (an unanchored rsync exclude). With `h100pull01`'s
    pulls (1.2 in 57 s; rc1, which rc3 matches to 0.13 GB, in 28 s), pull
    plus ready is about 167 s against 103 s (4B) and 216 s against 124 s
    (27B).
  - Kernel speed (`h100speed01`): rc1 (CUTLASS, otherwise the same serving
    code) against rc3, image defaults, the 96 agent trajectories one at a
    time, median of 3: 4B 79,615 → 73,029 prompt tok/s (−8.3%), 27B 15,201 →
    15,210. Instance terminated after the results were copied to the
    Storage Box.
- `h100cache04`, `h100rc31`/`32`, `h100warm01`, `h100det01`/`02`
  (`gleipnir-serve:1.3-rc4`: the 4B back on CUTLASS, `cb1495c2` baked in;
  campaign `sched-h100`, us-south-3, filesystem `gleipnir-h100-south3`,
  2026-12-11, user request, shared with the scheduling study `s07`/`s08`).
  - Build and caches: `capture_caches.sh` served the six configurations,
    every smoke passed; torch.compile 30–31 s (4B) and 56–58 s (27B), ready
    in 93–110 s and 146–161 s; `caches.tar` 906 MB. Not pushed.
  - Checks (`--baked --rebuild`, then `--auto-cases`): 6 of 6 and 3 of 3.
  - Warm restarts with the baked caches (`h100warm01`): the 4B (CUTLASS) gave
    six identical starts, ready in 66 s. The 27B drifted between starts (one
    of three off by 0.05) on the host's driver 570 with `cuda-compat-13-0`;
    `h100det01` located it in the FP8 weight GEMMs and `h100det02`, after
    the driver was upgraded to 580.105.08 in place, gave six identical starts
    ([finding](../../docs/findings/serving/h100_fp8_warm_start_race.md#driver-dependence)).
    `h100det01_broken_script` is a first attempt whose score parsing failed.
    rc4's checks and capture ran on driver 570; their smoke scores pass, but
    the 27B's are a draw from that drift.
- `h100cache05`, `h100rc41`/`42`, `h100warm02` (`gleipnir-serve:1.3-rc5`:
  `protect` is the prefix-caching default, `80353cb9` baked in; campaign
  `rc5-h100`, us-southeast-1, filesystem `gleipnir-h100`, driver 580.105.08,
  2026-12-11, user request).
  - Build and caches: built on the instance from 1.2; `capture_caches.sh`
    served the six configurations, every smoke passed; torch.compile 31–32 s
    (4B) and 57–59 s (27B), ready in 95–110 s and 146–162 s. rc5 is 6.24 GB
    compressed (`sha256:21f66cc6…`).
  - Checks (`--baked --rebuild`, then `--auto-cases`): 6 of 6 and 3 of 3; the
    `4b_protect_offload` and `27b_protect` receipts show policy `protect`.
  - Warm restarts with the baked caches (`h100warm02`): six per model, all
    identical within each model. The 4B (CUTLASS) scored 0.461921 / 0.595369
    and was ready in 66 s; the 27B (torch rowwise) scored 0.518555 / 0.415140,
    matching `h100det02`, and was ready in 86–92 s.
  - Not pushed. The image is saved with `docker save | zstd` on `gleipnir-h100`
    as `images/gleipnir-serve_1.3-rc5.tar.zst` (6.1 GB, checksum beside it),
    so it can be loaded and pushed without a rebuild. The instance was
    terminated after the results were copied to the Storage Box.

## Next image: B200 validation (frozen 2026-12-12, before its run)

User decisions, 2026-12-12: the B200 path gains the H100 path's features in
1.3; YaRN's quality is not rechecked on the B200, since YaRN changed no
frozen-ID metric by more than 0.0003 on the H100 and the earlier B200 YaRN
checks agree (27B leaderboard AUROC unchanged in the third decimal).

**Change.** `serve.py` on a B200 (and B300, through the hook; not checked
here):
- static YaRN x4 to 1,048,576 tokens by default, built as on the H100
  (`h100_stack.yarn_command` on the recorded `--hf-overrides`; both MXFP8
  envelope receipts cover 1,048,576). `--native-rope` serves 1.2's command
  exactly (262,144 tokens; with `--max-model-len 32768`, the recorded one);
- with `--prefix-caching`, the `protect` scheduler by default, one request
  at a time, as `gleipnir.serving.pooling_prefill_scheduler`: the prefill
  policies over the stack's source-bound `Vllm031PoolingScheduler`, neither
  file changed; `--scheduler calibrated` and `fcfs` (1.2's concurrent
  prefix mode) remain;
- `--kv-offload-gib N|auto`, the same tier and memory checks as the H100.

**Image.** rc6: built from this commit with rc5's `caches.tar`
(`h100cache05`) unchanged, since the H100 caches' keys do not involve the
B200 code, on a Lambda H100 that then runs `h100_check.py --baked --rebuild`
(6 cases) and two warm restarts per model, which must skip compilation.
The B200 caches are captured on
the B200 from rc6 (`image/slim/pod_capture_caches.sh`: the six
configurations of `capture_caches.sh`) and added as one layer (`crane
append`) to give rc7. The slim base was traced on the H100 only, so the
checks run in the image itself, on a Runpod B200 Pod started from it with
`/start.sh` and `PUBLIC_KEY` (the slim image's first Runpod start: SSH must
come up).

**Cases** (`image/b200_check.py`, inside the image; each starts the server,
runs `image/smoke.py`, checks receipts, stops it). Pass conditions:
- refusals before any server start: offload without `--prefix-caching`; a
  tier larger than available memory;
- `<model>_native` (`--native-rope`): 262,144 tokens without YaRN, Gigatoken
  effective, and the 248 synthetic identity scores equal image 1.0's B200
  rows (`results/release_serving/image10/fresh/`) for both models;
- `<model>_default`: YaRN to 1,048,576 in the command; finite scores at about
  200K, 512K and 1M tokens; Gigatoken effective; the YaRN identity rows are
  recorded as the new B200 reference (no gate);
- `<model>_protect` (`--prefix-caching`): prefix-cache hits; a burst of six
  mixed-length requests is reordered (receipt policy `protect`, one at a
  time, at least one ordering, no host tier, `PoolingPrefillScheduler`);
- `<model>_offload_auto` (`--prefix-caching --kv-offload-gib auto`): as
  `protect` with a host tier, sized within 2 GiB of available memory (the
  Pod's cgroup limit counts) minus 30 GiB; clearing only the GPU cache and
  rescoring gives host-tier hits within 0.02 of the GPU-cached score.

The container-limit refusal needs Docker and stays with the H100 check (the
sizing code is shared). Host RAM and the Pod's memory limit are recorded.

**Then.** rc7 on a fresh B200 Pod with no volume (pull, start, SSH, both
models' default and `protect` smoke, the B200 caches hit: torch.compile
well under rc6's cold time) and on a fresh Lambda H100 (pull, both models'
default smoke, H100 caches hit). A failing case is debugged on the Pod, then
recorded with its fix; B300 is not validated for the new options.

**Run (2026-12-12, user request).** Every case passed on `1.3-rc7`.
- **rc6** (`gleipnir-serve:1.3-rc6`, `ff7fec67` baked in, digest
  `0459d50e…`, zstd, pushed; campaign `rc6-h100`, us-southeast-1, driver
  580.105.08): built with `h100cache05`'s `caches.tar`; `h100rc51` 6 of 6;
  `h100warm03` two starts per model skipped compilation (torch.compile 0.4 s
  4B, 0.9 s 27B) with rc5's scores. Instance terminated after the push.
- **B200 Pod** `qvm9jjei2p1a9b` (US-NE-1, $8.99/h, `GPU-894b3998…`, driver
  595.112.13, 377 GB memory limit, no volume), started from rc6 with
  `/start.sh`: SSH came up. Three slim-image defects showed up:
  - FlashInfer's B200 modules (FP4 quantization, sampling, FMHA) rebuilt at
    startup and failed: the slim base lacks the cuRAND and NVTX headers
    their recorded dependencies name, and its gcc headers are newer than
    1.2's objects (`b200cache01_failed_headers`). Touching the objects only
    invalidated ninja's stored dependencies.
  - `/tmp` was 775 and `/root` 775 (`apt-get` failed): `capture_caches.sh`
    put directory entries in `caches.tar`, which reset their modes.
  - 1.2's B200 compile caches no longer hit (native starts compiled for 15
    s, 4B, and 20 s, 27B).
  With `libcurand-dev-13-0` and `cuda-nvtx-13-0` installed in the Pod, the
  modules rebuilt once and `pod_capture_caches.sh` ran the six
  configurations (`b200cache01`, every smoke passed).
- **`b200val01`** (frozen cases, same Pod): 10 of 10. Native RoPE: 0 of 248
  identity scores differ from image 1.0's B200 rows, for both models, with
  the rebuilt modules. YaRN to 1,048,576: 200K / 512K / 1M scored in 8.8 /
  9.5 / 33.6 s (4B) and 7.2 / 33.4 / 115 s (27B). `protect` reordered the
  burst (3–5 orderings, one at a time, `PoolingPrefillScheduler`); `auto`
  chose 320 GiB (4B) and 291 GiB (27B) from the Pod's cgroup limit, both in
  huge pages, populated in 13.4 / 7.1 s, and the host reload matched the
  GPU-cached score exactly. On the synthetic identity prompts YaRN moved the
  B200 scores by MAE 0.049 (4B, 33 of 248 flip at 0.5) and 0.073 (27B, 64
  flips) against native; not comparable with the H100's frozen-ID deltas
  (other prompts), and within reach of the earlier B200 27B leaderboard
  range (0.011–0.053). No gate (user decision above).
- **rc7** (`gleipnir-serve:1.3-rc7`, digest `aabbf2a8…`, 5.81 GB,
  pushed): rc6 plus three layers by `crane append`, file entries only
  (SHA-256 in `b200cache01/`): the two files changed since rc6
  (`39e5f767`: the Dockerfile adds the two packages, `capture_caches.sh`
  writes file entries only), the two packages with their dpkg records and
  `/tmp` 1777 and `/root` 700 (`packages.tar`, 136 MB), and every cache file
  written on the Pod since the first capture began (`caches_all.tar`, 558
  MB; the first attempt's compile caches predate `b200cache01`'s marker).
- **Fresh checks of rc7.** B200 Pod `4ato6aq5k9y93r` (no volume; Runpod
  placed it on the same host and GPU, so the pull may have been warm):
  `/tmp` 1777, `apt-get update` without `TMPDIR`; `b200fresh01` 6 of 6
  (native, default, `protect` per model), torch.compile 0.9–1.4 s, no ninja
  build, native identity equal to 1.0's rows and YaRN identity equal to
  `b200val01`'s (0 of 248, both models). Lambda H100 without a filesystem
  (campaign `fresh-h100`, us-southeast-1, driver 580.105.08): pulled in 62 s;
  `h100fresh01` served both models through the entrypoint (weights
  downloaded and verified), default and prefix-cached, ready in 78 / 59 s
  (4B) and 113 / 81 s (27B), torch.compile 0.4 / 0.9 s, scores equal to the
  H100 references, scheduler receipts `protect`. Both terminated after the
  results were copied to the Storage Box.

## Deferred image features

- **Optional persistent compile-cache mount**, mirroring
  `GLEIPNIR_MODEL_CACHE`. It saves about a minute per start; throughput is
  unaffected. It changes the image and needs a short fresh-machine check
  before release.

Opt-in prefix caching, once listed here, shipped in image 0.2. The next image
is planned in [YaRN by default, H100 support](../../docs/plans/yarn_default_context.md).

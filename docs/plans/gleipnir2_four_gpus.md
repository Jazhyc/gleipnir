# Version 2 image on H100, H200, B200 and B300

Status: image `2.0` released 2026-12-31; `2.0-rc7` ran on all four GPUs, `2.0-rc8` passed its check on a B200. NVFP4 experts with FP8 projections pass ID and OOD on the B300 and run on the B200.
Date: 2026-12-31.

Goal (user, 2026-12-31): image 2.0 is released once it serves Gleipnir 2 35B on all
four GPUs. The H100 stack is the
[H100 finding](../findings/serving/gleipnir2_h100_serving.md); the B300 stack is
[`adopted_stack.json`](../../experiments/serving/qwen4_latency/adopted_stack.json),
measured on a pre-0.36 nightly.

## Desk check (2026-12-31)

- **Same dependencies.** The nightly and vLLM 0.36.0 pin the same torch 2.14.0,
  FlashInfer 0.7.6.post1 and CuTe DSL 4.8.0.
- **Patches.** All 21 of the B300 stack apply to 0.36.0: 20 unchanged and
  `lazy_conv_tables` through its 0.36 form. The two files newly accepted
  (`qsa_prepare.py`, `_custom_ops.py`) differ only outside our edits. This shows that
  the edits fit, not that they run or keep their speed.
- **B200 (SM100).** `qsa_direct.py` refuses anything but SM103, so its attention takes
  vLLM's path. Kernels compiled for SM103 are not assumed to run on SM100 or the reverse.
- **H200 (SM90).** Same architecture as the H100, so its recipe, weights and caches should
  carry over; only the memory differs.

## Design

- **One image, two stacks** (`stacks.py`). `serve.py` reads the GPU's name: H100 and H200
  run `hopper`, B200 and B300 run `blackwell` (the adopted B300 stack). Other GPUs are
  refused unless `--stack` names one.
- **A patched vLLM for each stack** (`vllm_trees.py`), because the two edit four
  files differently. Each is the changed files plus links to the installed package.
- **Shared.** The scheduler, offload tiers, scoring endpoint and
  `gleipnir.serving.long_prompts`, which replaces three of the B300 patches
  (`hash_packed_tokens`, `pack_ids_once_check`, `pack_ids_once_send`).
- **Weights.** Two exports: FP8 experts and projections (Hopper), NVFP4 (Blackwell).
  `serve.py` refuses the wrong one, from the checkpoint's `config.json`.
- **N-gram table.** Host memory on Hopper, GPU memory on Blackwell, as each stack was
  adopted.
- **Kernels.** FlashInfer's prebuilt ones for SM90, SM100 and SM103, and our Blackwell
  library with the measured hash (`native.sha256`). About 1.7 GB more to download.
- **Caches.** One folder: Triton and FlashInfer name the GPU in their entries. Captured
  on each GPU and packed together.

## Checked without a GPU (2026-12-31)

Against the vLLM 0.36.0 wheel: both packages build, the H100's changed files are byte for
byte those of `2.0-rc5`, every changed module imports in both, and vLLM's own parser
accepts both sets of arguments.

## H100 (2026-12-31)

`2.0-rc7` on a Lambda H100 (driver 580.105.08), against `2.0-rc5`:

- 64.2K prompt tokens/s on the 96 trajectories, P50 158 ms and P95 425 ms, against
  63.1K, 161 ms and 429 ms.
- Scores equal the offline ones to rounding (at most 5.6e-17). Three 1M-token prompts:
  26.5 s each, identical scores.
- Ready in 70.8 s (71 s) in the check and 69.5 s in two more starts. `2.0-rc6` took 81 s,
  because the links hid the saved model description from vLLM.
- It downloads the public FP8 checkpoint, verifies it and is ready in 148 s.
- TraceLab at 32 sessions with a 150 GiB host tier, seed 0, `short-first` (on `2.0-rc6`,
  same serving code): mean 0.276 s, median 0.121 s, P99 3.38 s, 2,384 requests, against
  0.280 s, 0.127 s, 3.43 s and 2,355.
- Not run: a start with empty caches, which check 1 asks for (339 s when it was last
  measured, before `2.0-rc5`).
- Stock vLLM 0.36.0 serves the FP8 checkpoint too: 42K tokens/s, scores 0.013 from
  ours on average (at most 0.091), no decision changed at 0.5.

## H200 (2026-12-31)

`ghcr.io/jazhyc/gleipnir-serve:2.0-rc7` (digest `8306f9a6…`, 6.1 GB, zstd layers) on a
Runpod H200 SXM (US-GA-2, driver 595.112.13), asked for by the user to see that speed
and scores are sound. Results: `results/gleipnir2_h200/`.

- 68.4K and 68.6K prompt tokens/s in two starts, P50 148 and 145 ms, P95 401 and 400 ms
  (H100: 64.2K, 158 ms, 425 ms).
- **Scores: 95 of 96 equal the H100's; check 2 asked for all.** The shortest prompt
  (1,705 tokens) scores 0.9941 against 0.9964, the same in both starts. No decision
  changes at 0.5. The cause is not known; the hosts also differ in driver (595 against
  580) and FlashInfer keeps its tuning separately for each.
- Ready in 56 s with the weights on disk, 116 s with the download.
- 82.8 GiB for cached tokens (14.4M tokens), against 28.2 GiB on the H100.
- Not run: 1M-token prompts, TraceLab, a start from empty caches.

## B300 (2026-12-31)

[Finding](../findings/serving/gleipnir2_b300_image.md): checks 1 and 3 pass (191K tokens/s, 76 s to
ready), a 4-bit n-gram table costs no speed, and one GPU keeps up with 256 agent sessions.
The weights chosen afterwards have FP8 projections
([finding](../findings/serving/gleipnir2_b300_quality.md)).

## Left to do on GPUs

Runpod Pods cannot build Docker images; they start from one in a registry. So:

1. **Pods** started from `2.0-rc7-ssh-test` and `2.0-rc8-ssh-test`: the same layers, but starting
   SSH, because Runpod cannot replace an image's entrypoint. Both are deleted; push a new one for
   the next Pod.
2. **B300:** weights published as `Jazhyc/Gleipnir-2-35B-NVFP4` v1.0 (user, 2026-12-31; commit
   `b2e128b0`). Repeat the 256-session replay with them if that figure is to be quoted.
3. **B200:** done ([finding](../findings/serving/gleipnir2_b200_image.md)): checks 1 and 4 pass. Its caches
   are in `results/gleipnir2_b200/caches.tar`. The two sparse-attention kernels are now on
   there by default, which `2.0-rc7` predates.
4. **H200:** done, except what its section lists as not run.
5. **Image:** `2.0-rc8` (digest `dc195dbc…`) is `2.0-rc7` plus one 39 MB layer from commit `01dcb326`:
   changed code, `release.json` and the B200's and B300's kernels. It passed
   from an empty model folder on a B200. **`2.0`** (user, 2026-12-31; digest `cb75221f…`) adds
   `results/gleipnir2_b200/rc8_check/qtoken.tar` as one more layer, so that new containers do not
   rebuild a kernel (10 s).
   Replaced the same day (user) by digest `56930409…`: one 42 KB layer more, for the automatic
   host-memory cache, checked on an H100. The first `2.0` is kept as `2.0-rc9`, this one as `2.0-rc10`. Replaced
   again that day (user) by digest `97b9f3ae…` (`2.0-rc11`), with SSH and other commands, checked on a B200.

- `short-first` weighs waiting time with a speed set per stack (`GLEIPNIR_SCHEDULER_SPEED`).

## Checks before release

1. Each GPU: the image starts from empty and from captured caches, `check.py` passes on
   the 96 trajectories, and repeats are identical.
2. H200: scores identical to the H100's.
3. B300: speed on the 96 trajectories within 5% of the nightly stack's.
4. B200: speed measured for the first time; no threshold.
5. NVFP4 export: ID and OOD once on the deployed stack. The 0.899 OOD predates its NVFP4
   projections. Needs the user's go-ahead, like every rental.

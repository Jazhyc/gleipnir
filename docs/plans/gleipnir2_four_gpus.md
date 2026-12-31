# Version 2 image on H100, H200, B200 and B300

Status: in progress; `2.0-rc7` passed on an H100, the other three GPUs are to do.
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

## Left to do on GPUs

Runpod Pods cannot build Docker images; they start from one in a registry. So:

1. **Release candidate:** push `2.0-rc7` to GHCR for the Pods (needs the user's yes).
2. **B300 (Runpod, from that image):** export the NVFP4 checkpoint and put its hashes in
   `release.json` (`blackwell` is empty, so the image refuses to serve it without
   `--skip-verify`); capture caches; checks 1, 3 and 5. The patches have never run with
   forked engine processes or with the `short-first` order.
3. **B200:** checks 1 and 4 and its caches; also `GLEIPNIR_TRY_SM100=1`, which lets the
   two kernels tested only on SM103 run there.
4. **H200:** checks 1 and 2. Lambda has none, so this is a Runpod Pod too.
5. Add the new caches and hashes to the image as a last layer (`crane append`).

- `short-first` weighs waiting time with the H100's speed (55K tokens/s) on every GPU.

## Checks before release

1. Each GPU: the image starts from empty and from captured caches, `check.py` passes on
   the 96 trajectories, and repeats are identical.
2. H200: scores identical to the H100's.
3. B300: speed on the 96 trajectories within 5% of the nightly stack's.
4. B200: speed measured for the first time; no threshold.
5. NVFP4 export: ID and OOD once on the deployed stack. The 0.899 OOD predates its NVFP4
   projections. Needs the user's go-ahead, like every rental.

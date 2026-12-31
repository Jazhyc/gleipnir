# Version 2 image on H100, H200, B200 and B300

Status: in progress; desk check done, nothing run on the three new GPUs.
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

- **Two patch sets.** Hopper and Blackwell edit some of the same vLLM files. The image
  holds both patched versions and `serve.py` picks one, with its arguments, by the GPU's
  architecture.
- **Shared.** The scheduler, offload tiers, scoring endpoint and
  `gleipnir.serving.long_prompts`, which replaces three of the B300 patches
  (`hash_packed_tokens`, `pack_ids_once_check`, `pack_ids_once_send`).
- **Weights.** Two exports: FP8 experts and projections (Hopper), NVFP4 (Blackwell).
  `serve.py` refuses the wrong one for the GPU.
- **Caches.** One set per architecture (SM90, SM100, SM103), captured on that GPU.

## Checks before release

1. Each GPU: the image starts from empty and from captured caches, `check.py` passes on
   the 96 trajectories, and repeats are identical.
2. H200: scores identical to the H100's.
3. B300: speed on the 96 trajectories within 5% of the nightly stack's.
4. B200: speed measured for the first time; no threshold.
5. NVFP4 export: ID and OOD once on the deployed stack. The 0.899 OOD predates its NVFP4
   projections. Needs the user's go-ahead, like every rental.

# Next serving image: YaRN by default, H100 support

Status: in progress: implemented and validated on both GPUs as `1.3-rc7`
([release notes](../../experiments/release_serving/README.md#image-13-release-notes));
the `1.3` tag waits for the user's go-ahead.
Ships together with the admission-scheduling result on the TraceLab replay
(user, 2026-12-09); the text records any progress.

User decisions, 2026-12-09: YaRN becomes the default; the image gains H100
support; the cards keep their native-RoPE figures, and the release notes say
YaRN was found to change them insignificantly; validation uses a Runpod B200
for the B200 stack and a Lambda or Runpod H100 for the H100 stack.
Date: 2026-12-09.

## Why

Agent sessions outgrow the checkpoints' native 262,144 positions: in
TraceLab's coding-agent trace, 9.8% of rounds and 156 of 4,265 sessions go
past it, up to 991,972 tokens
([replay contract](../../experiments/serving/prefill_scheduling/README.md#tracelab-replay-contract-frozen-2026-12-09-before-its-runs)).
Today the image refuses those requests. Qwen's static YaRN x4 extends RoPE to
1,048,576 positions.

## Evidence so far

- **Short inputs.** On the H100 fast stack, YaRN moved no frozen-ID metric by
  more than 0.0003 for either model (4B AUROC 0.9779 → 0.9780; 27B
  0.9865 → 0.9864). Scores rise slightly (row MAE 0.013–0.018, 26–45 of 3,012
  decisions flip at 0.5). 4B OOD lost 0.002 AUROC and 0.004 pAUROC@20
  ([H100 run log](../../experiments/serving/h100_serving/README.md#run-log)).
- **Earlier B200 checks.** 4B canary MAE 0.028; 27B leaderboard parity MAE
  0.011–0.053 with AUROC unchanged in the third decimal, and 75 of 79
  over-length trajectories scored
  ([leaderboard finding](../findings/evaluation/control_leaderboard_trajectory_mode.md#yarn),
  [1M-context finding](../findings/serving/b200_context_million.md)).
- **Capacity.** The MXFP8 envelope receipts of both targets already cover
  1,048,576 tokens. A B200 served the 27B at 1M; one H100 cannot (its 27B KV
  cache holds about 622K tokens in BF16).
- **Not known.** Quality beyond 262,144 tokens: nothing was trained or
  evaluated there, so those scores stay unvalidated monitor outputs.

## Change

0. **H100 support.** `serve.py` picks the stack from the GPU `nvidia-smi`
   names: the B200 stack as today (B300 through the existing hook), and on an
   H100 the [H100 fast stack](../../experiments/serving/h100_serving/README.md)
   (FP8 per-channel projections, lean GDN worker, Gigatoken, CUDA graphs,
   32K chunks, BF16 FA3 attention). It moves from the experiment into
   `src/gleipnir/serving/` with the launch code it needs, and the image
   carries its SM90 native kernel caches (vLLM, Triton and Inductor caches
   are rebuilt in each container, as on the B200 since image 0.1). Its quality against BF16 was measured on
   2026-12-08 (4B ID 0.9326 vs 0.9332, OOD 0.8035 vs 0.8039; 27B ID 0.9419 vs
   0.9420 pAUROC@20). On an H100 the 27B's BF16 KV cache holds about 622K
   tokens, so it either serves with an FP8 KV cache (about 1.25M tokens;
   1.7% slower at c1, quality measured for the 4B only) or defaults to a
   524,288-token limit. User decision (2026-12-09): FP8 KV, if its 27B ID
   check passes. It passed (`kv27`, 2026-12-09: pAUROC@20 0.9424 native,
   0.9426 YaRN, vs 0.9420 BF16; 1,165,994 KV tokens with YaRN), so the 27B
   on H100 uses FP8 KV; see the
   [H100 record](../../experiments/serving/h100_serving/README.md).
1. **Image (`experiments/release_serving/serve.py`, `targets.py`).** The
   default limit becomes 1,048,576 with the YaRN override, built as in
   `h100_serving.run.yarn_command`: the checkpoint's own RoPE parameters with
   `rope_type: yarn`, factor 4 over 262,144, and the scaled
   `max_position_embeddings`. `extend_context` keeps binding the envelope
   receipts. A `--native-rope` switch restores today's behavior (native RoPE,
   at most 262,144 tokens) for exact comparison with the recorded runs.
   `--prefix-caching` keeps working; the TraceLab replay runs YaRN with
   align-mode caching.
2. **Scheduling option.** The TraceLab replay adopted `calibrated` (user,
   2026-12-10; [finding](../findings/serving/h100_tracelab_scheduling.md)),
   so the image serves it, with λ = 500 tokens/s, by default whenever prefix
   caching is on (`--scheduler fcfs` keeps vLLM's order; user, 2026-12-10). It also gains the host-memory
   KV tier ([`offload_connector`](../../src/gleipnir/serving/offload_connector.py),
   host-tier tokens priced at 0.05; user, 2026-12-10, after `s05`), opt-in
   with a size in GiB and only together with prefix caching. The tier is
   private anonymous memory with huge pages, populated in parallel (about
   11 s for 186 GiB instead of vLLM's 66 s from a `/dev/shm` file;
   `h100tier01`; user, 2026-12-10), so containers need no `--shm-size`. The
   image checks available memory, or the container's cgroup limit, against
   the requested tier before loading the model; `--kv-offload-gib auto`
   takes available memory minus 30 GiB (user, 2026-12-10). Both were measured on
   the H100 stack with the 4B only; the 27B gets the tier too (user,
   2026-12-10), checked for launch and reload only, and the validation below
   covers the B200 stack.
   - **Better scheduler before 1.3** (user, 2026-12-10). `s06` showed that
     `calibrated` prices only a request's own uncached work: on seed 1 the two
     near-1M-token sessions, served instead of starved, displace the other 34
     sessions' GPU blocks (their mean 15.7 → 24.9 s as the tier grew), and
     reloads cost more time than their copies. The
     [reload-aware scheduling contract](../../experiments/serving/prefill_scheduling/README.md#reload-aware-scheduling-frozen-2026-12-11-before-its-runs)
     (2026-12-11, design left to the agent by the user) tests protecting
     waiting sessions' cache, pricing what an admission would evict, and
     both; measured copy prices and a wait cap were left out there with
     reasons. The image ships whichever arm it selects, else `calibrated`.
     It selected `protect` (`s07`, `s08`), and without the host tier it also
     met the rule (`s09`), so `protect` is the default whenever prefix
     caching is on; `--scheduler calibrated` remains (2026-12-11). The 27B
     takes it with a launch and smoke check, in the image check's
     `27b_protect` case (passed on `1.3-rc5`, `h100rc41`).
     These costs only order the queue; users see prompt, cached and uncached
     token counts, never a scheduler cost (user, 2026-12-11).
3. **Weights and checkpoints.** Unchanged. YaRN goes in the serving command,
   not in `config.json`, so the release hashes and fetch checks stay valid.
4. **Stock route.** The `-BF16` cards' `vllm serve` recipe stays at 32,768
   tokens and gains the YaRN override as the documented way past 262,144.
5. **Startup** (user, 2026-12-10). Image 1.2 on an H100 takes 104 s (4B) and
   182 s (27B) to ready with the weights on disk: about 40 / 75 s before the
   engine starts, 30 / 59 s `torch.compile`, 20 / 33 s CUDA graph capture.
   - `fetch.py` hashes the checkpoint files in parallel (8 threads): the
     27B's 55.6 GB check falls from 37 s to 6 s on the H100 host, with the
     same per-file SHA-256 check.
   - The image ships complete vLLM, Inductor and Triton compile caches for
     each GPU, captured as whole directories after a clean start (0.1's
     trace-selected copy missed the cubins and failed with
     `KeyError: 'cubin'`); a fresh-machine start must hit them.
6. **Slim base** (user, 2026-12-10). Image 1.2 is 15.3 GB compressed, about
   10.5 GB of it Runpod's base image, which serving barely uses: its own
   torch 2.9.1 (3.3 GB compressed; the runtime brings torch 2.13), the full
   CUDA 13 development toolkit and cuDNN, Pythons 3.9–3.13, and DCGM,
   Grafana and Prometheus. The next image starts from Ubuntu 24.04 with
   Python 3.12.3 (the runtime venv's interpreter), only the CUDA 13 `nvcc`
   packages the H100 path's JIT builds need, and its own SSH start for
   `PUBLIC_KEY` (today the base's `/start.sh`), then copies the same runtime
   trees; target about 5 GB compressed. Before the build, every shared
   library the runtimes load must resolve without the old base (`ldd` over
   their `.so` files); the fresh-machine checks on both GPUs and the
   synthetic identity scores then decide it. One universal tag serves both
   GPUs; per-GPU tags were ruled out as over-optimization (user, 2026-12-10).

## Validation (before release)

B200 stack on a Runpod B200; H100 stack on a Lambda or Runpod H100.

- **B200 (user, 2026-12-12).** The B200 path gains YaRN, `protect` and the
  host tier in 1.3; the quality gate below is not repeated there. Checks:
  [B200 validation](../../experiments/release_serving/README.md#next-image-b200-validation-frozen-2026-12-12-before-its-run);
  `1.3-rc7` passed them and the fresh-machine checks on both GPUs.
- **Quality gate.** Frozen ID for both models on each GPU's image stack,
  YaRN against native on the same machine: neither macro AUROC nor pAUROC@20
  may drop by more than 0.01. On the H100 this is already met (`yarn02`); it
  is repeated on the B200 because that stack's precision (NVFP4, MXFP8)
  differs. The 27B FP8-KV H100 configuration, if chosen, gets its own ID
  check against the BF16 rows (the plan's 0.01 rule).
- **Card numbers and threshold.** Kept as measured with native RoPE (user,
  2026-12-09); the release notes give the YaRN deltas. The cards gain H100
  serving numbers from the H100 finding.
- **Smoke.** Image `smoke.py` per model: finite short, 200K, 512K and 1M
  scores, a prefix-cached launch with hits, startup within the current
  bounds.
- **Scheduling and offload on both stacks.** Neither has run on the B200
  stack. On each GPU's image stack, per model:
  - a `protect` prefix-cached launch: finite scores, cache hits and a
    scheduler receipt showing it was active;
  - an offload launch: score a long prompt, clear only the GPU prefix cache
    (`/reset_prefix_cache` without `reset_external`), score it again and
    get host-tier hits, with the two scores within the prefix-caching
    canary's 0.02;
  - a launch asking for a tier larger than available memory, which must
    refuse before loading the model, and `auto` refusing inside a small
    container (`--memory`);
  - the host's RAM recorded, so the docs can give a size.
- **27B offload gains.** The image offers the tier for the 27B (user,
  2026-12-10: supported, and useful on hosts with more memory) after a launch
  and reload check only. Its latency gain is unmeasured: a 27B TraceLab arm
  (`protect`, FP8 KV, with and without the tier, with a cached-versus-
  uncached ranking check) would measure it; not on an H100 for now (user).
- **Caches.** Re-trace the receipt allowlist and the native kernel caches
  (FlashInfer, cuDNN frontend, CuTe DSL) on both GPUs; the H100 stack adds
  SM90 entries. vLLM, Triton and Inductor caches stay out of the image.
- **Fresh-machine check.** Pull and run the candidate on a fresh B200 and a
  fresh H100 with no volume, as for images 0.2 and 1.0.
- **No speed run.** RoPE is a table lookup; the 1M-context timings stand
  (512K 11.7 s, 1M 43.1 s, 4B).

## Documentation at release

- `experiments/release_serving/README.md`: an image section, the
  context-limit section, and the scheduling and offload switches with their
  host requirements (RAM; the tier needs no `/dev/shm` since `42429498`).
- Scaling out (user, 2026-12-10), in the image section and the project
  README: one container per GPU, since both models fit on one GPU and the
  validated stack, scheduler and anonymous tier assume a single worker; route
  each session's requests to one replica (for example by hashing the session
  ID) so its growing prefix stays in that replica's cache, with the NGINX
  example in [`image/router/`](../../experiments/release_serving/image/router/)
  (consistent hashing on an `X-Session-ID` header; requests without it are
  spread at random and still score, without cache reuse; user, 2026-12-10;
  routing checked with `check_router.sh`); on a shared host
  give every container `--memory` or an explicit `--kv-offload-gib`, because
  `auto` otherwise lets the first container take nearly all host memory; and
  watch for one very long session dominating a replica (the open
  reload-displacement item). No shared cross-replica KV store, and no tensor
  or context parallelism: the user ruled TP out for the foreseeable future.
- Cards (`model_releases/hf/gleipnir-{4b,27b}{,-bf16}/README.md`): input
  limit 1,048,576; scores past 262,144 unvalidated; the YaRN score shift;
  `--native-rope`.
- Project README (running inference), `docs/current.md`, and a decision under
  `docs/decisions/serving/`.

## Not in scope

Other GPUs (A100, L40S, consumer cards) stay refused.

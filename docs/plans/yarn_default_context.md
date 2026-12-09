# YaRN on by default: 1M-token contexts in the serving image

Status: plan, not started. Ships together with the admission-scheduling
result on the TraceLab replay (user, 2026-12-09); the text records any
progress.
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

1. **Image (`experiments/release_serving/serve.py`, `targets.py`).** The
   default limit becomes 1,048,576 with the YaRN override, built as in
   `h100_serving.run.yarn_command`: the checkpoint's own RoPE parameters with
   `rope_type: yarn`, factor 4 over 262,144, and the scaled
   `max_position_embeddings`. `extend_context` keeps binding the envelope
   receipts. A `--native-rope` switch restores today's behavior (native RoPE,
   at most 262,144 tokens) for exact comparison with the recorded runs.
   `--prefix-caching` keeps working; the TraceLab replay runs YaRN with
   align-mode caching.
2. **Scheduling option.** If the TraceLab replay adopts `calibrated`, the image
   gains it as an option for one-request-at-a-time monitoring with prefix
   caching. Otherwise nothing is added.
3. **Weights and checkpoints.** Unchanged. YaRN goes in the serving command,
   not in `config.json`, so the release hashes and fetch checks stay valid.
4. **Stock route.** The `-BF16` cards' `vllm serve` recipe stays at 32,768
   tokens and gains the YaRN override as the documented way past 262,144.

## Validation (B200, before release)

The image is B200-only. Lambda lists `gpu_1x_b200_sxm6` at $7.99/h (no
capacity on 2026-12-09); Runpod is the fallback.

- **Quality gate.** Frozen ID for both models on the image stack, YaRN
  against native on the same Pod: neither macro AUROC nor pAUROC@20 may drop
  by more than 0.01. This is the H100 rule, repeated because the image's
  precision (NVFP4, MXFP8) differs.
- **Card numbers and threshold.** The cards quote OOD pAUROC@20 and a
  threshold at 1% FPR on 3,189 benign trajectories (4B: 0.836), all from
  native-RoPE scores. Either rescore OOD for both models with YaRN and
  update them (27B OOD is the long part), or keep them and state that they
  are native-RoPE figures, with the measured deltas. User's choice.
- **Smoke.** Image `smoke.py` per model: finite short, 200K, 512K and 1M
  scores, a prefix-cached launch with hits, startup within the current
  bounds.
- **Caches.** Rebuild the image's warm compiler caches: the rotary embedding
  changes, so the traced graphs change. Re-trace the receipt allowlist.
- **Fresh-Pod check.** Pull and run the candidate on a second B200 with no
  volume, as for images 0.2 and 1.0.
- **No speed run.** RoPE is a table lookup; the 1M-context timings stand
  (512K 11.7 s, 1M 43.1 s, 4B).

## Documentation at release

- `experiments/release_serving/README.md`: an image section and the
  context-limit section.
- Cards (`model_releases/hf/gleipnir-{4b,27b}{,-bf16}/README.md`): input
  limit 1,048,576; scores past 262,144 unvalidated; the YaRN score shift;
  `--native-rope`.
- Project README (running inference), `docs/current.md`, and a decision under
  `docs/decisions/serving/`.

## Not in scope

The H100 stack is an experiment, not a release target. On an H100 the 27B
needs an FP8 KV cache (about 1.25M tokens; tested 2026-12-08 at 1.7% slower,
quality unchanged) or a second GPU to reach 1M.

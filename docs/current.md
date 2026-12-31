# Current state

Status: current; update this page whenever a selection, release or open item
changes. Date: 2026-12-31.

What is in force now. Each line links to the document that owns the detail;
read that before acting on it. Historical notes are not a live compute
inventory: check the provider before assuming a machine or volume exists.

## Project status

- **Preparing the Gleipnir 2 35B release (user, 2026-12-30).** The H100 stack on
  stable vLLM 0.36.0 is settled: 64.1K prompt tokens/s served, about $0.021 per
  million, ID 0.9185 and OOD 0.8973 against the BF16 merge's 0.9207 and 0.8994
  ([finding](findings/serving/gleipnir2_h100_serving.md)). The
  [version 2 image](../experiments/release_serving/gleipnir2/README.md), which
  serves Gleipnir 2 alone, is a release candidate; it keeps the n-gram table in
  host memory and serves 32 agent sessions with a mean wait of 2.0 s, or 0.31 s
  with a host cache tier ([finding](findings/serving/gleipnir2_tracelab.md)). It
  also runs on the H200 (68.5K tokens/s) and the B300 (191K, 256 agent sessions at a mean
  wait of 0.49 s; [finding](findings/serving/gleipnir2_b300_image.md)), and on the B200
  (147K; [finding](findings/serving/gleipnir2_b200_image.md); [plan](plans/gleipnir2_four_gpus.md)). Its default
  order (`--order short-first`; user, 2026-12-31) with an SSD tier cuts the mean at 128 sessions
  from 3.8 to 1.7 s. The adapter, BF16
  and FP8 weights are public on Hugging Face (`Jazhyc/Gleipnir-2-35B-LoRA`, `-BF16`,
  `-FP8`, v1.0); the image is on GHCR as release candidate `2.0-rc7`. Prompts may fill the 1M-token window; quality above
  32K is not measured and out of scope for now.
- **Dropped for lack of funding (user, 2026-12-30):** the 1% and 0.1% FPR
  thresholds and the 4M-token context target. The release covers the native
  1M-token window.
- **Gleipnir 2 35B as it stands:**
  - **Candidate:** seed 2 of the NVFP4-expert recipe, 0.921 ID and 0.899
    Mean-OOD against Gleipnir 27B's 0.922 and 0.909 (see Next work).
  - **Adapter:** on the Storage Box at
    `research/gleipnir/results/gleipnir2_first_round/nvfp4-lr5e-5-s2/causal_adapter/`.
  - **Serving stack:** the round 4 kernels on one B300 (user, 2026-12-23;
    [decision](decisions/serving/gleipnir2_35b_serving_stack.md)), with NVFP4
    experts and projections and an NVFP4 KV cache.
  - **Speed and cost:** 187.7K prompt tokens/s one request at a time on the 96
    agent trajectories (the 200K target is not reached) and 10.3 s for a
    1M-token prompt. On demand that is $0.0138 per million prompt tokens,
    against $0.0437 for Gleipnir 27B and $0.0108 for the 4B. ID pAUROC@20 0.924.
  - **Projections:** the NVFP4 projections shift ID scores down (0.058 on
    average) without changing AUROC, so fit thresholds on the deployed stack
    (user decision).
- **A minimal release would need:**
  1. a yes to the B200's and B300's weights: NVFP4 experts with the H100's FP8 projections pass (ID 0.920,
     OOD 0.896) at 9% less speed; NVFP4 projections lose 0.011 on OOD
     ([finding](findings/serving/gleipnir2_b300_quality.md));
  2. that export on Hugging Face (the adapter, BF16 and FP8 are there);
  3. a serving recipe: stable vLLM 0.36.0 has Qwen 4 support, and the H100
     recipe targets it; image 2.0 has run on all four
     GPUs and needs a last layer with newer code, hashes and the Blackwell caches
     ([plan](plans/gleipnir2_four_gpus.md));
  4. a short write-up.

  About one GPU-hour on a B300 and one to two days of work, besides the H100
  recipe.
- **Latest base screen:** NemoChonk Nano (Mistral 5) scores 0.889 Mean-OOD
  unadapted, ahead of Qwen 4's 0.860
  ([finding](findings/evaluation/nemochonk_nano_ood.md)). It is parked (user):
  the strict OOD suite is close to saturated, and its training stack would
  have to be built.

## Released models

- **Gleipnir 4B v1.0 and 27B v1.0** on Hugging Face (adapters and merged BF16
  checkpoints; [root README](../README.md#released-models)). Same weights as
  4B v0.4 (the [three-seed average](../experiments/training/seed_average/README.md))
  and 27B v0.2. Mean-OOD pAUROC@20: 4B 0.804 BF16 / 0.770 optimized; 27B
  0.935 BF16 / 0.951 optimized, scored under the full teacher prompt
  ([decision](decisions/evaluation/evaluate_gleipnir_27b_under_the_full_teacher_prompt.md)).
- Gleipnir 9B is superseded by Gleipnir 4B.
- The technical report is
  [arXiv:2611.35673](https://arxiv.org/abs/2611.35673) (announced
  2026-11-30), linked from the
  [project page](https://jazhyc.github.io/gleipnir-monitor/); cite it as in
  the [root README](../README.md#citation).

## Evaluation contract

- [Research program](research_program.md#evaluation-contract) owns the
  contract: Mean-OOD pAUROC@20 on the frozen strict-OOD suite
  ([frozen inputs](decisions/evaluation/frozen_ood_comparability.md)) and the
  [CoT-removed ID set](decisions/evaluation/cot_removed_id_validation.md).
- Precision and kernel choices may select on the OOD suite under frozen rules
  ([decision](decisions/evaluation/precision_selection_on_ood.md)).
- Serving benchmarks use the 96 agent trajectories. Serve and price one
  request at a time (the recommended mode, for latency); higher concurrency is
  optional ([decision](decisions/serving/price_release_models_on_the_released_stack.md)).
- External BashArena-based sets are in-distribution; the control
  leaderboard's BashArena set is two-thirds trained-on
  ([finding](findings/evaluation/control_leaderboard_basharena_overlap.md)).
- On the leaderboard's held-out trajectory sets, the untuned 27B leads four of
  six at about $0.002 per trajectory
  ([finding](findings/evaluation/control_leaderboard_trajectory_mode.md)).

## Training

- Data: tool-trajectory rows only
  ([decision](decisions/training/train_gleipnir_4b_on_tool_trajectory_data_only.md)),
  Kimi K3 soft targets at temperature 1
  ([finding](findings/training/distillation_temperature.md)), with the
  [strict teacher-agreement filter](decisions/teachers/strict_teacher_filtering.md).
- Qwen3.5-4B recipe: `qwen35_4b_b200_default`, BF16/SDPA with the final-layer
  trim ([decision](decisions/systems/b200_bf16_sdpa_training_default.md)).
- Qwen3.8-27B recipe: `qwen38_27b_b200_default`
  ([decision](decisions/systems/qwen38_27b_b200_training_default.md)).
- Instructions: [training guide](agent_guides/training.md).

## Serving

- Two paths ([decision](decisions/serving/b200_monitor_score_reference.md#current-recipe)):
  stock vLLM BF16 for regular evaluation and adapter iteration; the optimized
  B200 recipe (FP8 attention projections, FP4 MLP/GDN, MXFP8 attention,
  [last-query final layer](decisions/serving/adopt_last_query_final_layer_attention_in_the_fp8_default.md),
  [GDN route gate](decisions/serving/gate_the_gdn_context_parallel_prefill_route_by_length.md)
  and [lean GDN host path](decisions/serving/adopt_the_lean_gdn_host_path_with_a_strided_gated_norm.md))
  only for QAD-adapted deployment candidates.
- The optimized recipe is bound by path and SHA-256 in
  [`serving_default.json`](../experiments/b200_inference_benchmark/serving_default.json)
  and resolved by `gleipnir.serving.reference.selected_serving_default`. Run it
  and `selected_score_reference` locally before editing any serving source; both
  only hash files.
- Prefix-cached serving is opt-in
  ([decision](decisions/serving/prefix_cached_serving.md)).
- The released stack ships as the `gleipnir-serve` image built by
  [`release_serving`](../experiments/release_serving/README.md).
- Instructions: [inference guide](agent_guides/inference.md).

## Standing policies

- Train text-only LoRAs causally, keep the FP32 master and export a
  checksum-tracked serving copy
  ([decision](decisions/training/train_text_only_loras_causally_and_export_serving_copies.md)).
- Frozen text evaluation runs on vLLM with literal decision-token logprobs
  ([decision](decisions/evaluation/default_frozen_text_evaluation_to_vllm.md)).
- Paid teacher caching is provider-sticky and auditable
  ([decision](decisions/teachers/make_paid_teacher_caching_provider_sticky_and_auditable.md)).
- Reuse warm compiler and kernel caches across compatible training runs
  ([decision](decisions/systems/persistent_training_compiler_cache.md)); short
  systems checks keep only their latest weights
  ([decision](decisions/systems/systems_training_adapter_retention.md)).
- New training-throughput screens are config-driven
  ([decision](decisions/systems/config_driven_systems_screens.md)).
- Future merged-weight QAT uses the selected reference arithmetic
  ([decision](decisions/quantization/qat_reference_training.md)); the 27B needs
  no QAD ([decision](decisions/evaluation/plot_gleipnir_at_optimized_serving_performance_no_qad_for.md)).
- Release models are priced at self-hosted B200 break-even from the released
  image's one-request throughput
  ([decision](decisions/serving/price_release_models_on_the_released_stack.md)).

## Code bound in place

The optimized serving runtime (servers, worker classes, scheduler) lives in
[`gleipnir.serving.stack`](../src/gleipnir/serving/stack/__init__.py), promoted
from its experiments on 2026-11-27. Accepted recipes still name the experiment
modules and source hashes they were validated with;
[`promotion.json`](../src/gleipnir/serving/stack/promotion.json) maps each to its
promoted path and hash, and `gleipnir.serving.sources` checks and applies it at
launch. The promotion is accepted
([decision](decisions/serving/promote_serving_stack.md)): a B200 check reproduced
`main`'s scores bit for bit for both models. Fifteen experiment directories still stay at
flat paths because kernel receipts or text-substitution generators bind their
remaining files; the
[experiments index](../experiments/README.md#kept-at-their-recorded-paths) lists
them.

## Next work

- **Base model:** Qwen4-35B-A3B is the selected base of Gleipnir 2 since
  2026-12-12 ([decision](decisions/evaluation/qwen4_35b_gleipnir2_base.md)),
  replacing Inkling 2 Mini for its upgrade path and long contexts. The monitor
  trained from it is **Gleipnir 2 35B** (user, 2026-12-16), so far the only
  Gleipnir 2 model. Unadapted it
  scores 0.860 in its FP8 recipe with a 4-bit KV cache (Inkling 0.884) and
  serves about 1.6 times as fast
  ([experiment](../experiments/evaluation/qwen4_ood/README.md)). The trainer
  supports it through an opt-in recipe, brought up on one B200 on 2026-12-13
  at about 30 s per 132K-token update with ART's TileLang QSA kernel
  ([finding](findings/systems/qwen4_b200_training_bringup.md)). A first
  profiling round on 2026-12-14 cut that to 17.2 s
  ([finding](findings/systems/qwen4_b200_training_speed.md)) and two more on
  2026-12-15 to 7.5 s, about 14% MFU
  ([finding](findings/systems/qwen4_b200_training_speed_rounds2_3.md)), and a
  fourth to 4.9 s on a B300 (19% faster than a B200 at 3% more per hour; about
  21% MFU) with fused hyper-connections, QuACK expert GEMMs and a
  query-blocked QSA kernel ([finding](findings/systems/qwen4_training_speed_round4.md)); new
  runs use a BF16 residual stream (user decision) and the speed options
  ([decision](decisions/systems/qwen4_training_speed_recipe.md)), cleared for
  release training by an evaluated comparison against the bring-up path.
  Speed work has stopped (user, 2026-12-16). The first Gleipnir 2 35B
  (2026-12-16, B300, 5e-5 kept after an LR screen) scores 0.910 ID / 0.898
  Mean-OOD (teacher prompt 0.916 / 0.899) against Gleipnir 27B's 0.922 / 0.909
  (0.942 / 0.935); the optimized recipe matched the bring-up path and is
  cleared for release training, and Qwen 4 monitors are evaluated with the
  student prompt (user, 2026-12-16;
  [finding](findings/training/gleipnir2_first_round.md)). NVFP4 routed-expert
  GEMMs (`training.expert_precision=nvfp4`) train 12% faster with the same
  quality (0.914 ID, 0.898 Mean-OOD on the same rows and seed) and are part
  of the release recipe (user, 2026-12-16). Three seeds of that recipe span
  1.3 ID and 0.46 OOD points; their weight average falls below the seed mean,
  so seed 2 (0.921 ID, 0.899 Mean-OOD) is the Gleipnir 2 35B candidate.
  Further levers: [notes](plans/qwen4_training_optimization.md).
- **H100 serving:** the fast stack (FP8 projections, lean GDN, Gigatoken,
  graphs) serves both models 1.38–1.46× faster than stock vLLM on a Lambda
  H100 with negligible quality change; FP8 attention does not help
  ([finding](findings/serving/h100_serving_port.md)). The B200 stack stays
  cheaper per token.
- **Admission scheduling:** PrefillOnly's cache-aware shortest-job-first
  admission against FCFS, with prefix caching and one request at a time, on
  a Lambda H100 ([experiment](../experiments/serving/prefill_scheduling/README.md)).
  On TraceLab agent sessions it cuts mean latency 60–94% once contexts
  outgrow the 4B's prefix cache (16–32 sessions), at the cost of a longer
  extreme tail. The rule is met, and `calibrated` is adopted for the image,
  as the default whenever prefix caching is on (user, 2026-12-10). An FP8 KV cache doubles the
  cache and wins at 16 sessions but loses at 32 (FP8 attention is about 30%
  slower at 100K–1M tokens); the user ruled it out for the 4B (2026-12-10). A 150 GiB
  host-memory KV tier (vLLM's offloading connector, host-priced
  `calibrated`) cuts the mean 97% at 8–16 sessions and the worst wait at 32
  from 396 s to 106 s, but not the 32-session mean; the user adopted it for
  the image anyway (2026-12-10) ([finding](findings/serving/h100_tracelab_scheduling.md)).
  For 1.3, `protect` replaces `calibrated` as the prefix-caching default: the
  same order, but before each admission the waiting sessions' cached blocks
  are moved out of eviction's way. At 32 sessions it cut mean latency 42%
  with the tier and 13% without, and matched `calibrated` at 8–16 sessions
  ([finding](findings/serving/h100_tracelab_scheduling.md#reload-aware-scheduling)).
- **YaRN by default:** static YaRN x4 left frozen-ID AUROC within 0.0003
  for both models on the H100 stack; a
  [plan](plans/yarn_default_context.md) makes 1M tokens the image default
  and adds H100 support, to ship with the scheduling result; the 27B on H100
  uses an FP8 KV cache, which passed its ID check.

## Open items

- **TokenGate pilot** (user, 2026-12-25): learned token pruning for Gleipnir 2
  35B, prototyped on two Lambda H100s ([plan](plans/tokengate_pilot.md)). The
  ungated H100 epoch reproduced the B300 arm (ID 0.9106 against 0.9098;
  [record](../experiments/training/tokengate_pilot/README.md)). No gated
  epoch reaches the bar (within 0.02 of full context at 25% kept): the same
  setting scored 0.873 and 0.795 with two seeds (random blocks 0.796 and
  0.750), and centring, keep rates of 10-50% and matching the full pass gave no
  clear gain. The blocks the full model reads most do work without any training
  (0.849 against 0.722 for random blocks and 0.885 at full context on 1,024 ID
  rows), and a scorer at layer 3 that predicts them reaches 0.795. Larger
  scorers and layer 7 did no better, and short tests that start the gate from that
  scorer reach 0.853 (0.896 at full context, one seed), and a full epoch from it is
  the best gated run (0.940 at full context, 0.930 at 51% kept, 0.889 at 26%) but
  still loses 0.052 at 26%. On OOD it falls to 0.882 at full context (candidate
  0.899) and 0.848 at 51% kept, so the ID gain does not carry over. Paused and out
  of scope for Gleipnir 2 (user, 2026-12-27); a later attempt would start from a
  [stronger teacher for the block scores](plans/tokengate_pilot.md#if-this-is-reopened).
- **Left from the 2026-12-16 queue** (paused). Evaluation speed was worked
  on 2026-12-17 on a B300. The nightly re-profile found no reason to move the
  pin ([result](../experiments/evaluation/qwen4_ood/README.md#result-96-trajectories-pin-against-nightly-2026-12-17-b300)).
  Block selection runs vLLM's top-k plus split tie settling instead of the
  threshold form. The serving work is in the
  [serving record](../experiments/serving/qwen4_latency/README.md). Not run:
  the nightly's long prompts and retrieval, the per-arm overheads, and:
  1. the [token-slack diagnostic](../experiments/serving/qwen4_token_slack/README.md)
     on the Gleipnir 2 35B candidate (training-free lower bound, ahead of a
     possible TokenGate-style trained gate).
- The 27B on H100 drifted run to run when it started with warm compile
  caches: vLLM's CUTLASS FP8 GEMM races on the MLP gate_up projection
  ([finding](findings/serving/h100_fp8_warm_start_race.md)). The server now
  runs the 27B on torch's rowwise FP8 GEMM. `1.3-rc3` (torch for both
  models, not pushed) passed every check, kept frozen ID quality for both and
  started in 75 s (4B) and 96 s (27B) against 1.2's 110 s and 159 s, but the
  4B served 8.3% slower on torch's kernel, so the 4B returned to CUTLASS
  (user, 2026-12-11). `1.3-rc4` (4B on CUTLASS, caches recaptured, not
  pushed) passed every check with six identical 4B warm restarts. On a host
  with driver 570 the 27B drifted between starts again; driver 580 fixed it,
  and the server warns below 580
  ([finding](findings/serving/h100_fp8_warm_start_race.md#driver-dependence)).
  `1.3-rc5` (`protect` as the prefix-caching default, not pushed) passed
  every H100 check on driver 580, with six identical warm restarts per model.
  The B200 path gained YaRN, `protect` and the host tier (user, 2026-12-12);
  `1.3-rc7` (pushed as a candidate) passed the B200 checks and fresh-machine
  checks on a B200 and an H100
  ([run](../experiments/release_serving/README.md#next-image-b200-validation-frozen-2026-12-12-before-its-run)).
  Released as `1.3` on 2026-12-12 (user go-ahead), with the cards and project
  page ([release notes](../experiments/release_serving/README.md#image-13-release-notes)).
- Build a new `gleipnir-serve` image from the promoted stack.
- Released adapters never adapted the Gated DeltaNet projections. Include them,
  or ablate them, in future training.
- Long findings may later be condensed.
- Runpod: no network volumes remain (both deleted 2026-11-27 after their
  unique masters were copied to the Storage Box;
  [inventory](findings/operations/runpod_volume_inventory.md)). GPU work runs
  from the `gleipnir-serve` image or a fresh `uv sync --locked` environment.

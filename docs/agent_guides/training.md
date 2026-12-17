# Training instructions

These instructions are required for the tasks routed here by the root
[AGENTS.md](../../AGENTS.md). Standing preferences were moved from that
file on 2026-10-07; their scope and historical acceptance remain intact.

Also read [compute.md](compute.md) before launching or operating a run.

Future binary tool-trajectory training defaults to strict teacher/source-label
agreement filtering. Use the shared campaign preparation path; the
[filtering decision](../decisions/teachers/strict_teacher_filtering.md) defines the rule,
provenance, historical-contract handling and explicit control opt-out.

## Reuse validated training recipes

Standing user preference, 2026-10-06: short systems-training optimization checks
overwrite a shared scratch adapter/master instead of retaining weights for
every condition. Keep per-trial configurations, timings, losses, gradient
diagnostics, tensor digests and numerical receipts. Preserve one frozen original
initialization for matched resets, compiler/kernel caches, and full research
training/evaluation adapters. Expendable historical systems weight copies were
explicitly authorized for deletion; this does not authorize deleting quality
artifacts or caches. Use `results/systems_training_scratch/` for mutable weights
and clearly mark receipts that point there as references to an overwritten slot.
For ordinary Trainer screens, set `systems_adapter_scratch: true` in the screen
configuration/job; this suppresses checkpoint copies and redirects only weights,
while metadata stays per trial. Keep historical frozen configs unchanged.

Standing user preference, 2026-10-05: keep a persistent, resident training worker
when iterating on training-stack optimizations. Reuse the loaded model, compiler
and kernel caches, native plans and packed frozen weights across compatible
trials. Reset FP32 adapters, optimizer/scheduler state, RNG and data order for
matched comparisons; verify reset correctness when establishing a worker.
Do not reload the model, repeat full-shape replay or rerun unchanged startup
diagnostics for every trial. Keep finite/missing-gradient update checks and run
targeted checks when an intervention changes arithmetic or the supported envelope.
Record the worker PID, active configuration and artifact/queue paths so later
sessions can inspect and reuse it. Restart when changes require it or after a
diagnosed failure; preserve artifacts and disk caches. This preference does not
authorize launching new billable capacity or terminating existing capacity.
The default B200 training recipe is BF16 with SDPA attention
([decision](../decisions/systems/b200_bf16_sdpa_training_default.md), 2026-10-16). It
supersedes the 2026-10-05 native FP4/FA4 default. The FP4/FA4 recipe remains
the systems optimization baseline.

Standing user preference, 2026-10-02: once a recipe has been validated, reuse
its recorded startup validation and begin ordinary training without repeating
numerical comparison canaries, packing isolation probes or longest-batch memory
preflights. This instruction supersedes the repeated-startup-gate requirements
below for unchanged validated recipes. Supported hard/soft binary loss mixtures
and learning-rate sweeps do not by themselves require repeating those probes.
Rerun diagnostics when hardware, kernel/compiler versions, precision, batching,
packing code, supported objective family or context/memory envelope materially
changes, when failures give reason to doubt the recipe, or when requested.
Keep input/provenance checks and finite/missing-gradient checks during updates.
Record the validation reference and its checksum; mark reused/skipped checks
explicitly instead of claiming a new pass. Preserve historical failed receipts.
Serving artifacts still need adapter-specific score parity before evaluation.

## H100 Qwen3.5 training

For text-only Qwen3.5 training on H100s, do not silently use Transformers'
Torch gated-delta fallback. Use the causal-LM loader and verify the isolated,
pinned `flash-linear-attention==0.5.2` and `fla-core==0.5.2` kernels before model
import. The proven eager recipe is microbatch 8 with gradient accumulation 4
(effective batch 32) and `torch.compile=false`; preserve that recipe unless a
matched benchmark supports a change. Prefer standard QLoRA (4-bit NF4, double
quantization, BF16 compute) when it permits the proven batch at high adapter
ranks. Preflight the largest rank, fail closed if FLA is unavailable, and record
kernel, quantization, batch, memory, and throughput metadata for every campaign.
For direct-boundary objectives, avoid materializing full-sequence vocabulary
logits when it prevents the proven batch; use a matched, recorded selected-token
projection consistently across the campaign.

## Single-B200 Qwen3.5-4B training

For single-B200 Qwen3.5-4B training, use the user-selected
`systems_screen@_global_: qwen35_4b_b200_default` profile, which aliases
`qwen35_4b_b200_packed_sdpa_trim` (the untrimmed recipe stays available as
`qwen35_4b_b200_packed_sdpa`):
- BF16 MLPs; all 24 GDN layers use pinned FlashQLA with BF16 Q/K/V and FP32
  gates/normalization;
- full attention uses segmented causal SDPA;
- unquantized BF16 base, no model checkpointing, 16,384-token packing budget,
  logical batch 32 and FP32 master adapters;
- reuse the accepted BF16/SDPA startup receipt, and reject missing/nonfinite
  gradients before updates;
- compiled final-layer trim (layer 31 computed only at decision positions),
  guarded by its own pre-update canary.

See the [BF16/SDPA decision](../decisions/systems/b200_bf16_sdpa_training_default.md).

The other recipes stay available by explicit profile name:
- native FP4/FA4: `qwen35_4b_b200_fp4_mlp`, with its warmed03 receipt and
  `selected_finite` acceptance; see
  [its decision](../decisions/systems/b200_native_fp4_training_recipe.md);
- BF16/FA4: `qwen35_4b_b200_bf16_fa4`, with its accepted 10% ceiling;
- composite FP4/SDPA: `qwen35_4b_b200_fp4_mlp_sdpa`.

Preserve original-FLA comparison profiles, and do not change frozen campaigns'
recorded precision or receipts.

## Single-B200 Qwen3.8-27B training

Use `systems_screen@_global_: qwen38_27b_b200_default`, which aliases
`qwen38_27b_b200_packed_sdpa_trim_attn12`: the 4B BF16/SDPA/trim recipe plus
checkpointing of all GDN layers and attention layers 3, 19, 35 and 51, with
the other 12 attention layers stored. See the
[27B decision](../decisions/systems/qwen38_27b_b200_training_default.md), including
what the first 27B campaign must still validate.

## Qwen4-35B-A3B training

Qwen 4 trains only with `packing_recipe: qwen4_transformers_qsa`, in the lock's
`train` stack (`./setup_dev.sh train`: Transformers 5.27.1, PEFT 0.22.0, torch
2.14.1+cu130, FLA 0.5.2); the GPU also needs the causal-conv1d build and
TileLang target from the kernel archive named in the
[profile record](../../experiments/systems/qwen4_training_profile/README.md#results).
New runs set the [speed decision](../decisions/systems/qwen4_training_speed_recipe.md)'s
options. The [bring-up record](../../experiments/systems/qwen4_training_bringup/README.md)
lists what the recipe refuses, the expert-rank budget and the GPU checks still
owed. Adapt the Gated DeltaNet projections and give the routed experts their own
`expert_rank`; never adapt the indexer.

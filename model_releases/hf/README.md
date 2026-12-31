# Hugging Face adapter releases

This directory holds the reviewed, tracked inputs for the Gleipnir 4B, 9B
and 27B Hugging Face releases. The large model files remain under ignored
`results/` paths and are copied into an ignored staging directory only after
their checksums and adapter contracts pass.

Prepare the release directories with (`--model 4b|9b|27b` for one):

```bash
python scripts/prepare_hf_adapter_release.py
```

This creates `results/huggingface_release/Gleipnir-{4B-LoRA,9B,27B-LoRA}/`. A model whose
recipe differs from the shared `training` block (the 27B: strict-filtered
tool trajectories only, BF16 base) overrides those fields in its own
`training` entry. Each directory contains:

- the FP32 causal-LM PEFT adapter at the repository root;
- the parity-checked Qwen image-text/vLLM key layout under `vllm/`;
- the exact compact student prompt and prompt contract;
- a concise training summary and a checksum-complete release manifest; and
- the corresponding reviewed model card.

Inspect those staged trees before publishing. Uploading is intentionally a
separate, explicit operation because it creates public external repositories:

```bash
python scripts/upload_hf_adapter_release.py \
  --release-dir results/huggingface_release \
  --namespace Jazhyc
```

Use `--private` for a private canary. The uploader verifies every staged file
against `release_manifest.json` before contacting Hugging Face and refuses to
reuse a pre-existing repository unless `--allow-existing` is given.

The adapter weights and release metadata are distributed under the MIT License,
which is included in each staged repository. The Qwen base-model terms and the
terms of the upstream training data and teacher provider still apply.

Published: `Jazhyc/Gleipnir-27B` (2026-10-18; public), in the Efficient Control
Monitoring collection after Gleipnir 4B and 9B. First upload `7a932209`; the
card was then corrected to describe what it is trained for (tool-use agent
sabotage/exfiltration monitoring, no deception datasets) at `e5c4a7a6`, with
all 12 files verified against `release_manifest.json` on the Hub.

Versioning: the repos are research previews. Each was tagged `v0.1` on
2026-10-18 at its current commit (4B `411bdb7c`, 9B `bd86dda2`, 27B
`e5c4a7a6`). Retrained adapters on the same base go to the same repo with a
card changelog and the next `v0.x` tag; a public launch rewrites the cards and
tags `v1.0`; a different base model gets a new repo name.

Gleipnir 4B v0.2 (2026-10-20): the exact three-seed weight average of the
strict-filtered tool-trajectory-only recipe shared with the 27B
([seed average](../../experiments/training/seed_average/README.md)). It is a rank-384
adapter, so its config sets `lora_rank: 384`. It was staged with
`--output-dir results/huggingface_release_v0.2` and uploaded with
`--allow-existing` as commit `7776a3e3`. All 10 manifest files were verified
on the Hub, and the commit is tagged `v0.2`; `v0.1` still pins the mixed-data
adapter. The 9B and 27B cards still list the v0.1 4B numbers in their
comparison tables.

Card update (2026-10-20, user request), with no new tags because the weights
are unchanged:
- **Gleipnir 27B** recommends and reports the full teacher prompt (0.9352
  Mean-OOD, 0.9420 CoT-removed ID pAUROC@20; [decision](../../docs/decisions/evaluation/evaluate_gleipnir_27b_under_the_full_teacher_prompt.md)).
  Its config sets `evaluation_prompt: teacher`, so `teacher_prompt.txt` and the
  teacher template hash are staged with it. Commit `694b5239`; 11 files
  verified.
- **Gleipnir 4B**'s comparison row for the 27B now shows those numbers.
  Commit `c20114a1`; 10 files verified. `v0.2` still points to the release
  commit.
- **Gleipnir 9B** is marked superseded by Gleipnir 4B v0.2 (user request):
  similar OOD quality (0.8212 against 0.8108 pAUROC@20, within seed noise) at
  about 3.3 times the hosted cost. It is kept as a research artifact, and its
  comparison table is refreshed. Commit `9c4c246e`; 10 files verified.

Card update (2026-12-12, user request), with no new tags: all four cards
recommend serving image 1.3 (1M-token prompts, B200 or H100). Hub commits
`26d23ef8`, `817530f1`, `316b31b4`, `c256b3d7`, each README verified.

Gleipnir 4B v0.3 (2026-10-20, user request): the v0.2 average plus same-model
QAD for optimized serving ([QAD](../../experiments/quantization/qad_v02/README.md)).
- **Source.** The release adapter is the QAD master (`0716efc1…`) in the
  campaign-layout copy `results/qad-v02-01/4b/monitor`. Its
  `training_metadata.json` was added there to record the base, the QAD
  receipt and the starting adapter.
- **Results.** The card reports BF16 serving (0.8039 OOD, 0.9332 ID
  pAUROC@20) and optimized serving (0.7703 OOD, 0.9117 ID, 1.89 times BF16
  throughput).
- **Publication.** Staged at `results/huggingface_release_v0.3` and uploaded
  as commit `e36aa2bb`. All 10 files were verified on the Hub, with no stale
  files, and the commit is tagged `v0.3`; `v0.1` and `v0.2` remain pinnable.

## Gleipnir 2 35B

Release key `2-35b`, seed 2 of `gleipnir2_first_round`; no `vllm/` copy, since vLLM
serves the merged checkpoints. Cards: `gleipnir-2-35b{,-bf16,-fp8,-nvfp4}/README.md`. The
BF16 and FP8 checkpoints (FP8 also covers the dense projections, unlike Qwen's) are
built and uploaded on a GPU host by `gleipnir.adapters.qwen4_merge` and
`experiments.serving.gleipnir2_h100.export --projections`.

## Merged BF16 repositories and the serving image

From Gleipnir 4B v0.4 and 27B v0.2, each model also has a merged BF16
repository: `Jazhyc/Gleipnir-4B-BF16` and `Jazhyc/Gleipnir-27B-BF16`. Their
cards are `gleipnir-{4b,27b}-bf16/README.md`. A model's adapter and BF16
repositories carry the same version tag.

- **Building them.** The checkpoints are byte-identical remerges of the
  evaluated merges. They are built and uploaded on the B200 build Pod (never
  staged on the cluster), using
  [`experiments/release_serving`](../../experiments/release_serving/README.md).
- **Release record.** `experiments/release_serving/release_manifest.json`
  records the file hashes, HF commits and the optimized serving image
  `ghcr.io/jazhyc/gleipnir-serve:0.1`.

Gleipnir 2 35B v1.0 (2026-12-31, public): `Jazhyc/Gleipnir-2-35B-LoRA`, `-BF16` (the
adapter merged in FP32) and `-FP8` (for H100 and H200, commit `c932fefa`, which the
[version 2 image](../../experiments/release_serving/gleipnir2/README.md) downloads).
Every weight file's hash was compared on the Hub. The BF16 weights equal the evaluated
merge, and the FP8 ones the evaluated export. `-NVFP4` (for B200 and B300, commit
`b2e128b0`) followed the same day: NVFP4 experts and n-gram table, FP8 projections, all files equal
to the evaluated export except the `.gitattributes` rule the Hub adds.

The same evening the four cards were updated without new tags: the NVFP4 card names image
`2.0` (`952fc016`), and the LoRA (`1ddc660a`), BF16 (`7c5d6df7`) and FP8 (`b8b34185`) cards
link the NVFP4 checkpoint.

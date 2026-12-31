---
base_model: Jazhyc/Gleipnir-2-35B-BF16
base_model_relation: quantized
library_name: transformers
pipeline_tag: text-generation
license: mit
language:
- en
tags:
- ai-control
- agent-monitoring
- sabotage-detection
- tool-use
- monitoring
- research-artifact
- decision-model
---

# Gleipnir 2 35B (FP8)

This repository holds [Gleipnir 2 35B](https://huggingface.co/Jazhyc/Gleipnir-2-35B-LoRA),
an AI control monitor that scores visible tool-using agent trajectories for
covert unauthorized actions, as a standalone checkpoint
in FP8, for one GPU with 80 GB such as an NVIDIA H100. Headline result: 0.897
Mean-OOD pAUROC@20 on the project's H100 serving stack, against 0.899 for BF16.

**This is not Qwen's standard FP8 recipe.** The format is the same (E4M3 weights
with one scale per 128x128 block), but the attention and Gated DeltaNet
projections, which Qwen keeps in BF16, are in FP8 here too:

| Part | `Qwen/Qwen4-35B-A3B-FP8` | This checkpoint |
| --- | --- | --- |
| Routed experts | FP8 | FP8, adapter merged first |
| Attention and Gated DeltaNet projections | BF16 | **FP8**, adapter merged first |
| N-gram table | FP8 | Qwen's, unchanged |
| Everything else | BF16 | BF16, adapter merged where it applies |

The model card, results, training details and limitations are in
[`Jazhyc/Gleipnir-2-35B-LoRA`](https://huggingface.co/Jazhyc/Gleipnir-2-35B-LoRA), which
also keeps the FP32 adapter for merging or fine-tuning.

- **Technical report** of the first generation, whose data and training
  objective this model shares: *Lightweight Restraints for Powerful Agents: AI
  Control Monitors That Decide in One Forward Pass*,
  [arXiv:2611.35673](https://arxiv.org/abs/2611.35673).
- **Project page:** <https://jazhyc.github.io/gleipnir-monitor/>.

## Usage

@@VLLM@@

## Provenance

The adapter was merged into `Qwen/Qwen4-35B-A3B` at revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8` in FP32 and quantized once, without a
BF16 merge in between, whose rounding loses much of the adapter's small updates
to the experts. Each block's scale is its largest absolute weight divided by 448.
Unchanged tensors, the draft (multi-token prediction) layer included, come from
`Qwen/Qwen4-35B-A3B-FP8` at revision `96ea0a8503cae69ab63ba4710bce595e50d2998e`.
`gleipnir_fp8_export.json` records the file hashes and each tensor's rounding
error.

## Changelog

- **v1.0.** First release.

## License

MIT, as for the adapter. Users must also comply with the `Qwen/Qwen4-35B-A3B`
terms (Apache 2.0) and the upstream dataset terms described in the main model card.

## Citation

```bibtex
@misc{ferrao2026gleipnir,
  title         = {Lightweight Restraints for Powerful Agents: AI Control Monitors That Decide in One Forward Pass},
  author        = {Ferrao, Jeremias and Rajeev Kumar, Abhinav},
  year          = {2026},
  eprint        = {2611.35673},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  doi           = {10.48550/arXiv.2611.35673},
  url           = {https://arxiv.org/abs/2611.35673}
}
```

Pin the repository revision you used in your experiments.

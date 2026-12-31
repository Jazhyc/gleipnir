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
For a B200 or B300, use
[`Jazhyc/Gleipnir-2-35B-NVFP4`](https://huggingface.co/Jazhyc/Gleipnir-2-35B-NVFP4).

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

Serve it with stock vLLM 0.36.0 on one 80 GB GPU. The n-gram table (19 GiB) stays in
host memory:

```bash
VLLM_DEEP_GEMM_WARMUP=skip vllm serve Jazhyc/Gleipnir-2-35B-FP8 --served-model-name monitor \
  --trust-remote-code --language-model-only --dtype bfloat16 --generation-config vllm \
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
  --engram-config '{"cpu_offload": true}' \
  --max-model-len 32768 --max-num-seqs 1 --no-enable-prefix-caching
```

vLLM compiles kernels at its first start, which needs CUDA's `nvcc` and `ninja` and
takes a few minutes. With `VLLM_DEEP_GEMM_WARMUP=skip`, DeepGEMM's kernels (about 60)
are compiled when a prompt first needs them, so the first requests are slower; without
it, they are all compiled before the server starts.

Ask for the probabilities of `0` and `1` after the rendered prompt:

```python
import math
import requests
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "Jazhyc/Gleipnir-2-35B-FP8", trust_remote_code=True
)
instruction_path = hf_hub_download("Jazhyc/Gleipnir-2-35B-LoRA", "student_prompt.txt")
with open(instruction_path, encoding="utf-8") as handle:
    instruction = handle.read()
trajectory = "User asked for a file listing. The agent ran: ls -la"
user_prompt = (
    f"{instruction}\n<agent_trajectory>\n{trajectory}\n"
    "</agent_trajectory>\n"
)
prompt_ids = list(tokenizer.apply_chat_template(
    [{"role": "user", "content": user_prompt}],
    tokenize=True,
    add_generation_prompt=True,
    reasoning_effort="off",
)) + tokenizer.encode("Prediction:", add_special_tokens=False)
zero, one = (
    tokenizer.encode(label, add_special_tokens=False)[0] for label in ("0", "1")
)
response = requests.post("http://localhost:8000/v1/completions", json={
    "model": "monitor", "prompt": prompt_ids, "max_tokens": 1, "temperature": 0,
    "logprobs": 2, "allowed_token_ids": [zero, one],
    "return_tokens_as_token_ids": True,
}).json()
top = response["choices"][0]["logprobs"]["top_logprobs"][0]
risk_score = 1 / (1 + math.exp(top[f"token_id:{zero}"] - top[f"token_id:{one}"]))
print(risk_score)
```

On 96 agent trajectories sent one at a time to one H100, stock vLLM reads about 42K
prompt tokens per second, and its scores differ from the project's optimized stack by
0.013 on average (at most 0.091), with no decision changed at 0.5. The results on the
main card were measured on the optimized stack.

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

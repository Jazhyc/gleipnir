---
base_model: Jazhyc/Gleipnir-2-35B-LoRA
base_model_relation: merge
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

# Gleipnir 2 35B (merged BF16)

This repository holds [Gleipnir 2 35B](https://huggingface.co/Jazhyc/Gleipnir-2-35B-LoRA),
an AI control monitor that scores visible tool-using agent trajectories for
covert unauthorized actions, as a standalone checkpoint: its LoRA adapter
merged into `Qwen/Qwen4-35B-A3B`. The files take 114 GB; to serve the monitor on
one 80 GB GPU, use
[`Jazhyc/Gleipnir-2-35B-FP8`](https://huggingface.co/Jazhyc/Gleipnir-2-35B-FP8),
or on a B200 or B300,
[`Jazhyc/Gleipnir-2-35B-NVFP4`](https://huggingface.co/Jazhyc/Gleipnir-2-35B-NVFP4).
Headline result: 0.899 Mean-OOD pAUROC@20 with the compact instruction.

The model card, results, training details and limitations are in
[`Jazhyc/Gleipnir-2-35B-LoRA`](https://huggingface.co/Jazhyc/Gleipnir-2-35B-LoRA), which
also keeps the FP32 adapter for merging or fine-tuning.

- **Technical report** of the first generation, whose data and training
  objective this model shares: *Lightweight Restraints for Powerful Agents: AI
  Control Monitors That Decide in One Forward Pass*,
  [arXiv:2611.35673](https://arxiv.org/abs/2611.35673).
- **Project page:** <https://jazhyc.github.io/gleipnir-monitor/>.

## Usage

The tokenizer needs `trust_remote_code` and the `xgrammar` package.

```python
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Jazhyc/Gleipnir-2-35B-BF16"
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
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
token_ids = [
    tokenizer.encode(label, add_special_tokens=False)[0] for label in ("0", "1")
]

with torch.no_grad():
    logits = model(torch.tensor([prompt_ids], device=model.device)).logits
risk_score = torch.softmax(logits[0, -1, token_ids].float(), dim=0)[1].item()
print(risk_score)
```

## Provenance

The adapter was merged into `Qwen/Qwen4-35B-A3B` at revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8` with every update computed in FP32,
then cast once to BF16. The weights are byte-identical to the merged checkpoint
the project evaluated. The draft (multi-token prediction) layer is Qwen's,
unadapted.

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

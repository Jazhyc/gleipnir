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

# Gleipnir 2 35B (NVFP4)

This repository holds [Gleipnir 2 35B](https://huggingface.co/Jazhyc/Gleipnir-2-35B-LoRA),
an AI control monitor that scores visible tool-using agent trajectories for
covert unauthorized actions, as a standalone checkpoint for NVIDIA Blackwell GPUs
(35 GB; tested on a B200 and a B300). Headline result: 0.896 Mean-OOD
pAUROC@20 on a B300, against 0.899 for BF16. For an H100 or H200, use
[`Jazhyc/Gleipnir-2-35B-FP8`](https://huggingface.co/Jazhyc/Gleipnir-2-35B-FP8).

Only the experts and the n-gram table are in 4 bits:

| Part | Format |
| --- | --- |
| Routed experts | NVFP4, adapter merged first |
| Attention and Gated DeltaNet projections | FP8 (E4M3, one scale per 128x128 block), adapter merged first |
| N-gram table | NVFP4 |
| Everything else | BF16, adapter merged where it applies |

The projections are in FP8 because NVFP4 ones lowered Mean-OOD pAUROC@20 to 0.888.

The model card, results, training details and limitations are in
[`Jazhyc/Gleipnir-2-35B-LoRA`](https://huggingface.co/Jazhyc/Gleipnir-2-35B-LoRA), which
also keeps the FP32 adapter for merging or fine-tuning.

- **Technical report** of the first generation, whose data and training
  objective this model shares: *Lightweight Restraints for Powerful Agents: AI
  Control Monitors That Decide in One Forward Pass*,
  [arXiv:2611.35673](https://arxiv.org/abs/2611.35673).
- **Project page:** <https://jazhyc.github.io/gleipnir-monitor/>.

## Results

| Serving | ID pAUROC@20 | Mean-OOD pAUROC@20 | Mean-OOD AUROC |
| --- | ---: | ---: | ---: |
| **This checkpoint, B300** | **0.920** | **0.896** | **0.954** |
| BF16 | 0.921 | 0.899 | 0.952 |

The two Mean-OOD pAUROC@20 values differ by 0.003 (95% bootstrap interval 0.0005 to
0.005). This format was chosen among several with the OOD set, so its OOD score is
slightly optimistic. Individual scores move by about 0.03 from BF16, so fit any
decision threshold on the checkpoint you deploy.

On 96 agent trajectories sent one at a time, the project's image reads 155K prompt
tokens per second on a B300 and 147K on a B200, whose scores differ from the B300's by
at most 0.010. ID and OOD were not measured on a B200.

## Usage

The project's image below is the only server this checkpoint was tested with. It runs a patched vLLM 0.36.0. The formats are ones stock vLLM 0.36.0 reads, but
serving this checkpoint with it is untested. The image needs NVIDIA driver 580 or newer,
and downloads the checkpoint into the mounted folder if that is empty:

```bash
docker run --gpus all --shm-size 16g -p 8000:8000 \
  -v /path/to/checkpoint:/models/gleipnir-2-35b ghcr.io/jazhyc/gleipnir-serve:2.0
```

`--shm-size` limits the shared memory that the server's processes use to pass data to
each other (Docker's default is 64 MB). The
[image's README](https://github.com/Jazhyc/gleipnir/blob/main/experiments/release_serving/gleipnir2/README.md)
explains every option.

Send the rendered prompt as token ids; the answer's `score` is the risk score:

```python
import requests
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "Jazhyc/Gleipnir-2-35B-NVFP4", trust_remote_code=True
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
response = requests.post("http://localhost:8000/v1/monitor/score", json={"prompt": prompt_ids})
print(response.json()["score"])
```

## Provenance

The adapter was merged into `Qwen/Qwen4-35B-A3B` at revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8` in FP32, then the experts and projections were
quantized. The projection tensors are those of `Jazhyc/Gleipnir-2-35B-FP8` v1.0, and the
n-gram table, which the adapter does not change, was quantized from BF16.
`projections_receipt.json` and `gleipnir_ngram_nvfp4.json` record the rounding errors.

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

# Version 2 image: Gleipnir 2 35B on one H100, H200, B200 or B300

Status: not published. `2.0-rc5` was built and checked on a Lambda H100 only; the
code here also covers the other three GPUs and has not been built yet
([plan and open checks](../../../docs/plans/gleipnir2_four_gpus.md)). Speed and
quality on the [H100](../../../docs/findings/serving/gleipnir2_h100_serving.md) and
of the [B300 stack](../../../docs/decisions/serving/gleipnir2_35b_serving_stack.md).

Serves Gleipnir 2 alone, on stable vLLM 0.36.0 and driver 580 or newer. The GPU
decides what runs:

| GPU | Checkpoint to mount | N-gram table (19 GiB) |
|---|---|---|
| H100, H200 | FP8 | host memory, which leaves the GPU room for more cached tokens |
| B200, B300 | NVFP4 | GPU memory |

The wrong checkpoint is refused. `-- --engram-config '{"cpu_offload": false}'` (or
`true`) moves the table.

```bash
docker run --gpus all --shm-size 16g -p 8000:8000 -v /path/to/checkpoint:/models/gleipnir-2-35b:ro gleipnir-serve:2.0-rc5
```

```bash
curl -s localhost:8000/v1/monitor/score -H 'content-type: application/json' -d '{"prompt": "..."}'
```

The answer holds `score`, `margin`, the two `logprobs` and `prompt_tokens`.
`prompt` is text or token ids. Options go after the image name:
`--prefix-caching` (by default requests with little uncached text go first and long
prompts pause for them; `--order protect` does not pause them, `--order fcfs` is
arrival order), `--kv-offload-gib N` with it
(sessions evicted from the GPU stay in N GiB of host memory; start the container
with `--shm-size` of N + 16 GiB), `--kv-offload-dir /kv` with that (they also
go to a mounted SSD folder, whose least recently used files are deleted to keep
`--kv-offload-reserve-gb`, 100 by default, free), `--max-model-len` to lower the limit, and any `vllm serve`
flag after `--`. Prompts may fill the model's window of 1,048,576 tokens; detection
quality is measured up to 32K.

| File | What it does |
|---|---|
| `serve.py` | Entrypoint: checks the GPU and checkpoint, sets the measured settings, starts the server |
| `stacks.py` | The patches, settings and weights of the two GPU families |
| `vllm_trees.py` | Makes a patched vLLM package for each family when the image is built |
| `blackwell_*.json`, `native.sha256` | The B300 stack's activation ranges, and the hashes of its compiled kernels |
| `release.json` | SHA-256 of each checkpoint's files, except the export's receipt; `repo` is empty until the weights are published |
| `Dockerfile`, `build.sh`, `requirements.txt` | The build; every kernel patch checks the vLLM file it changes |
| `check.py` | The 96 agent trajectories against offline scores |

**Kernel caches.** `CACHES` names one archive for each GPU; only the H100's exists
(Triton, FlashInfer, DeepGEMM; 57 MB). Without it the first start takes 339 s. To
make one, start an image with a folder mounted at `/opt/gleipnir/cache`, run
`check.py` and one 1M-token prompt, and pack that folder as
`opt/gleipnir/cache`.

**Startup.** 62 s to ready with the weights in memory, 265 s before this work:
DeepGEMM's kernels are kept in the image (149 s), the weights are hashed while
they load, vLLM's decoding kernels are skipped, fewer CUDA graphs are recorded,
Python bytecode is shipped, the engine process is forked, and `fastsafetensors`
reads the weights.

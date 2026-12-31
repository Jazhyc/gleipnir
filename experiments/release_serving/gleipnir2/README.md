# Version 2 image: Gleipnir 2 35B on one H100

Status: `2.0` release candidate built and checked on a Lambda H100, not
published. Speed and quality of the stack:
[finding](../../../docs/findings/serving/gleipnir2_h100_serving.md).

Serves Gleipnir 2 alone, on stable vLLM 0.36.0. Needs one H100 (80 GB) and
driver 580 or newer, and about 19 GiB of free host memory for the n-gram table,
which leaves the GPU room for more cached tokens
(`-- --engram-config '{"cpu_offload": false}'` puts it on the GPU). Mount the
FP8 checkpoint:

```bash
docker run --gpus all --shm-size 16g -p 8000:8000 -v /path/to/checkpoint:/models/gleipnir-2-35b:ro gleipnir-serve:2.0-rc5
```

```bash
curl -s localhost:8000/v1/monitor/score -H 'content-type: application/json' -d '{"prompt": "..."}'
```

The answer holds `score`, `margin`, the two `logprobs` and `prompt_tokens`.
`prompt` is text or token ids. Options go after the image name:
`--prefix-caching` (with `--order fcfs` for arrival order; by default
requests with the fewest uncached tokens go first; `--order joint`, for about 128
sessions, also pauses long prompts for short ones), `--kv-offload-gib N` with it
(sessions evicted from the GPU stay in N GiB of host memory; start the container
with `--shm-size` of N + 16 GiB), `--kv-offload-dir /kv` with that (they also
go to a mounted SSD folder, whose least recently used files are deleted to keep
`--kv-offload-reserve-gb`, 100 by default, free), `--max-model-len` to lower the limit, and any `vllm serve`
flag after `--`. Prompts may fill the model's window of 1,048,576 tokens; detection
quality is measured up to 32K.

| File | What it does |
|---|---|
| `serve.py` | Entrypoint: checks the GPU and checkpoint, sets the measured settings, starts the server |
| `release.json` | SHA-256 of the checkpoint's files; `repo` is empty until the weights are published |
| `Dockerfile`, `build.sh`, `requirements.txt` | The build; every kernel patch checks the vLLM file it changes |
| `check.py` | The 96 agent trajectories against offline scores |

**Kernel caches.** `caches.tar` holds the kernels compiled on an H100 (Triton,
FlashInfer, DeepGEMM; 57 MB). Without it the first start takes 339 s. To renew
it, start an image with a folder mounted at `/opt/gleipnir/cache`, run
`check.py` and one 1M-token prompt, and pack that folder as
`opt/gleipnir/cache`.

**Startup.** 62 s to ready with the weights in memory, 265 s before this work:
DeepGEMM's kernels are kept in the image (149 s), the weights are hashed while
they load, vLLM's decoding kernels are skipped, fewer CUDA graphs are recorded,
Python bytecode is shipped, the engine process is forked, and `fastsafetensors`
reads the weights.

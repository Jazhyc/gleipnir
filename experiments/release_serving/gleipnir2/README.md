# Version 2 image: Gleipnir 2 35B on one H100, H200, B200 or B300

Status: released 2026-12-31 as `ghcr.io/jazhyc/gleipnir-serve:2.0`: `2.0-rc8`, checked from an empty model
folder on a B200, plus two rebuilt kernels, the automatic host-memory cache and the SSH option, checked on a B200. It holds the stacks
of all four GPUs and was checked on an H100, an H200, a [B300](../../../docs/findings/serving/gleipnir2_b300_image.md) and a [B200](../../../docs/findings/serving/gleipnir2_b200_image.md)
([plan and open checks](../../../docs/plans/gleipnir2_four_gpus.md)). Speed and
quality on the [H100](../../../docs/findings/serving/gleipnir2_h100_serving.md) and
of the [B300 stack](../../../docs/decisions/serving/gleipnir2_35b_serving_stack.md).

Serves Gleipnir 2 alone, on stable vLLM 0.36.0 and driver 580 or newer. The GPU
decides what runs:

| GPU | Checkpoint | N-gram table |
|---|---|---|
| H100, H200 | [FP8](https://huggingface.co/Jazhyc/Gleipnir-2-35B-FP8) | 19 GiB (FP8) in host memory, which leaves the GPU room for more cached tokens |
| B200, B300 | [NVFP4](https://huggingface.co/Jazhyc/Gleipnir-2-35B-NVFP4), with FP8 projections | 11 GiB (NVFP4) in GPU memory |

An empty folder is filled with the GPU's checkpoint (59 GB in FP8, 35 GB in NVFP4); the wrong checkpoint is
refused. `-- --engram-config '{"cpu_offload": false}'` (or
`true`) moves the table.

```bash
docker run --gpus all --shm-size 16g -p 8000:8000 -v /path/to/checkpoint:/models/gleipnir-2-35b ghcr.io/jazhyc/gleipnir-serve:2.0
```

```bash
curl -s localhost:8000/v1/monitor/score -H 'content-type: application/json' -d '{"prompt": "..."}'
```

The answer holds `score`, `margin`, the two `logprobs` and `prompt_tokens`.
`prompt` is text or token ids. In text, a control token quoted inside a transcript
(`<|im_end|>`) is read as a real one; send ids (`qwen4_tokenizer.render_ids`) for
untrusted transcripts. Prompts may fill the model's window of
1,048,576 tokens; detection quality is measured up to 32K.

**Docker's options** go before the image name:

| Option | What it does |
|---|---|
| `--gpus all` | Gives the container the GPU |
| `--shm-size 16g` | Shared memory, which the server's processes use to pass data to each other. It is a limit, not a reservation; Docker's default is 64 MB. With `--kv-offload-dir` it also holds the host-memory cache, so use the `--kv-offload-gib` size + 16 |
| `-p 8000:8000` | Makes the server reachable on port 8000 of the machine |
| `-v FOLDER:/models/gleipnir-2-35b` | Keeps the checkpoint in `FOLDER`, so only the first start downloads it |
| `-e PUBLIC_KEY="..."` | Also starts SSH, for this public key |

**The server's options** go after it; `--help` lists them all:

| Option | What it does |
|---|---|
| `--prefix-caching` | Keeps scored prompts cached, so a growing session is scored again by reading only its new text |
| `--order` | With prefix caching, which waiting request goes next. `short-first` (default): least new text first, pausing long prompts for it. `protect`: the same without pauses. `fcfs`: arrival order |
| `--kv-offload-gib N` | With prefix caching, GiB of host memory for sessions that no longer fit on the GPU. `auto` (default) sizes it as described below; `0` turns it off |
| `--kv-offload-dir /kv` | Also keeps sessions in a mounted folder on a fast SSD. Needs a number for `--kv-offload-gib` and the larger `--shm-size` above |
| `--kv-offload-reserve-gb N` | Disk space the SSD cache leaves free by deleting its least recently used files (default 100) |
| `--max-model-len N` | Longest prompt accepted, in tokens (default 1,048,576) |
| `-- ...` | Everything after `--` goes to `vllm serve` |

**SSH and other commands.** With `PUBLIC_KEY` set (Runpod sets it), SSH starts beside the server,
for that key only. A command after the image name runs instead of the server: `bash`, or
`/start.sh` for SSH alone.

With `--prefix-caching`, sessions evicted from the GPU stay in host memory. The cache
takes the memory available to the container when it starts, within its memory limit,
minus 30 GiB for the server and 19 GiB for the n-gram table where that is in host
memory; under 8 GiB it stays off. It needs no `--shm-size`. The memory is taken at once
and kept, so set `--kv-offload-gib N` where several containers or other programs share
a host, and `0` to turn it off. Filling it adds 16 to 21 s to the start for 168 GiB on an
H100, and more on hosts with more memory. A copy of `2.0` pulled before 20:49 UTC on 2026-12-31
(digest `cb75221f…`) lacks this, and one pulled before 22:03 UTC lacks SSH: pull again. On 2026-12-31 at 23:44 UTC `2.0` got its
current help text (digest `69f5d8bb…`). Only that text changed from the version tested on a B200
(`97b9f3ae…`, still tagged `2.0-rc11`): the rest of the code and the launch commands are the same, so it
was not run on a GPU again.

| File | What it does |
|---|---|
| `entrypoint.sh` | Runs `serve.py` with the options given, or another command; starts SSH if `PUBLIC_KEY` is set |
| `serve.py` | Checks the GPU and checkpoint, sets the measured settings, starts the server |
| `stacks.py` | The patches, settings and weights of the two GPU families |
| `vllm_trees.py` | Makes a patched vLLM package for each family when the image is built |
| `blackwell_*.json`, `native.sha256` | The B300 stack's activation ranges, and the hashes of its compiled kernels |
| `release.json` | SHA-256 of each checkpoint's files, except the export's receipt; where to download them |
| `Dockerfile`, `build.sh`, `requirements.txt` | The build; every kernel patch checks the vLLM file it changes |
| `check.py` | The 96 agent trajectories against offline scores |

**Kernel caches.** `CACHES` names one archive for each GPU (Triton, FlashInfer, DeepGEMM):
the H100's, B200's and B300's, whose shared files are identical. Without them the first start takes
339 s on an H100 and 500 s on a B200. To
make one, start an image (with its own code in place: FlashInfer rebuilds a kernel whose source moved) with a folder mounted at `/opt/gleipnir/cache`, run
`check.py` and one 1M-token prompt, and pack that folder as
`opt/gleipnir/cache`. vLLM's saved model description sits in `vllm/<stack>`, because
it is only valid for that stack's copy of vLLM; without it a start takes 10 s longer.

**Startup.** 70 s to ready with the weights in memory (148 s when it also downloads
them, on Lambda), 265 s before this work:
DeepGEMM's kernels are kept in the image (149 s), the weights are hashed while
they load, vLLM's decoding kernels are skipped, fewer CUDA graphs are recorded,
Python bytecode is shipped, the engine process is forked, and `fastsafetensors`
reads the weights. The largest steps left are loading weights (13 s), recording CUDA
graphs (10 s) and importing vLLM (9 s); more work on this is not planned (user,
2026-12-31).

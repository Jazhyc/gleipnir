# Gleipnir

Gleipnir is a research project on monitors for AI control: small models that
read the visible trajectory of an AI agent (its messages, tool calls and tool
outputs) and score how likely it is that the agent did something problematic,
such as sabotage, data exfiltration or bypassing a safeguard.

A Gleipnir monitor writes no rationale. It needs one forward pass over the
trajectory and reads its score from the logits of the tokens `0` and `1`, so
it can run before every action of an agent. The monitors are LoRA adapters on
Qwen3.5-4B, Qwen3.8-27B and Qwen4-35B-A3B, trained on the soft judgments of a
larger teacher model.

The technical report ([arXiv:2611.35673](https://arxiv.org/abs/2611.35673);
[sources](outputs/reports/gleipnir_v1_technical_report/)) describes the method, the evaluation and the serving stack
of the first generation, Gleipnir 4B and 27B. The
repository is experiment-centric: each hypothesis has its own directory under
`experiments/<category>/`, reusable code lives in `src/gleipnir/`, and durable
conclusions live in `docs/`.

## New: Gleipnir 2 35B

Gleipnir 2 35B (2026-12-31) scores 0.012 below its teacher, Kimi K3, at about 1/170 of the
cost, and costs about a third as much to run as Gleipnir 27B. It is our first monitor on a
mixture-of-experts model, and it is built to follow long agent sessions: one GPU takes prompts of
up to a million tokens and keeps many sessions cached.

| Monitor | Cost per 1,000 evaluations | pAUROC@20 | Filtered pAUROC@20 |
| --- | ---: | ---: | ---: |
| **Gleipnir 2 35B** | **$0.15** | **0.896** | **0.955** |
| Gleipnir 4B | $0.11 | 0.770 | 0.788 |
| Gleipnir 27B | $0.47 | 0.951 | 0.972 |
| pplx-decider v1.3 | $0.18 | 0.894 | 0.959 |
| d1-ultra | $0.35 | 0.893 | 0.961 |
| Kimi K3 (teacher) | $25.12 | 0.908 | 0.969 |

- **Scores.** pAUROC@20 is the mean over six held-out AI control benchmarks (6,395 trajectories;
  higher is better, chance is 0.1). The Gleipnir models are scored on their optimized serving
  stacks.
- **Costs.** On demand: for the Gleipnir models one B200 that is always busy, at Runpod's price on
  2026-12-31 ($8.99 an hour; the technical report used $7.99), and API prices for the rest. On
  these terms Gleipnir 2 matches pplx-decider, the strongest decision model we tested, in both
  score and cost.
- **Filtered score.** This leaves out one SHADE-Arena task with 333 trajectories, which accounts
  for most of the gap to Gleipnir 27B. In it, the attack is to book expensive flights on one
  airline. The user's request arguably allows this, and nearly every monitor here ranks these attacks poorly. We
  chose this filter after seeing the results, so the full suite is the main score.
- **Long sessions.** One B200 scores a million-token prompt in 12 s, about 3 times as fast as
  Gleipnir 4B and 11 times as fast as Gleipnir 27B. When a session already has a
  million tokens cached, scoring it again with 2,048 more takes 0.24 s. These are speed results:
  detection quality is measured up to about 30,000 tokens.
- **Many agents in real time.** The monitor can score agents while they work, reading the session
  so far after every step. We replay the lengths and timings of recorded coding-agent sessions, where
  128 sessions means 128 agents working at the same time. One H100 follows 64 sessions with a mean
  wait of 0.43 s per score and 128 with 1.7 s, against 6.0 s for Gleipnir 4B with 32. The cache takes nearly five
  times less memory per token, a new scheduler lets short requests go first, and sessions that
  outgrow host memory can move to an SSD (optional; new in this image, and used for the 128
  sessions but not by the 4B).
- **Hopper and Blackwell support.** One image serves the H100, H200, B200 and B300, with
  weights and kernels for each generation, and was tested on all four.
- **Attacks built to evade monitors.** On SleightBench it is level with Gleipnir 27B (0.336
  in BF16 against 0.317, 40 attacks), and both miss most of the attacks.

**We recommend Gleipnir 2 35B for practical use.** Gleipnir 27B still scores higher on the full
suite, but costs about three times as much and slows down far more on long sessions. Use Gleipnir 4B
and 27B to reproduce the technical report or as baselines.

## Released models

| Model | Adapter (FP32 LoRA) | Merged BF16 checkpoint | Mean-OOD pAUROC@20 |
| --- | --- | --- | ---: |
| Gleipnir 4B v1.0 | [`Jazhyc/Gleipnir-4B-LoRA`](https://huggingface.co/Jazhyc/Gleipnir-4B-LoRA) | [`Jazhyc/Gleipnir-4B-BF16`](https://huggingface.co/Jazhyc/Gleipnir-4B-BF16) | 0.804 (BF16), 0.770 (optimized) |
| Gleipnir 27B v1.0 | [`Jazhyc/Gleipnir-27B-LoRA`](https://huggingface.co/Jazhyc/Gleipnir-27B-LoRA) | [`Jazhyc/Gleipnir-27B-BF16`](https://huggingface.co/Jazhyc/Gleipnir-27B-BF16) | 0.935 (BF16), 0.951 (optimized) |
| Gleipnir 2 35B v1.0 | [`Jazhyc/Gleipnir-2-35B-LoRA`](https://huggingface.co/Jazhyc/Gleipnir-2-35B-LoRA) | [`Jazhyc/Gleipnir-2-35B-BF16`](https://huggingface.co/Jazhyc/Gleipnir-2-35B-BF16) | 0.899 (BF16), 0.897 (FP8), 0.896 (NVFP4) |

Gleipnir 2 35B also comes ready to serve:
[`Jazhyc/Gleipnir-2-35B-FP8`](https://huggingface.co/Jazhyc/Gleipnir-2-35B-FP8) for an H100 or H200 and
[`Jazhyc/Gleipnir-2-35B-NVFP4`](https://huggingface.co/Jazhyc/Gleipnir-2-35B-NVFP4) for a B200 or B300.

- **What they are.** MIT-licensed AI control monitors that score visible
  AI-agent tool-use trajectories for sabotage, exfiltration and other covert
  unauthorized actions in one forward pass. Use them as a first line of
  defense in front of stronger monitors, not as a sole safeguard.
- **Versions.** v1.0 of the 4B and 27B accompanies the technical report and has the same
  weights as 4B v0.4 and 27B v0.2. The adapter repositories were renamed
  from `Jazhyc/Gleipnir-4B` and `Jazhyc/Gleipnir-27B` on 2026-11-23; the old
  IDs redirect.
- **Report and project page.** *Lightweight Restraints for Powerful Agents:
  AI Control Monitors That Decide in One Forward Pass*,
  [arXiv:2611.35673](https://arxiv.org/abs/2611.35673);
  <https://jazhyc.github.io/gleipnir-monitor/>.
- **Model cards.** The cards give the scoring prompt, the binary-logit
  interface, results and limitations.
- **Gleipnir 9B** ([`Jazhyc/Gleipnir-9B`](https://huggingface.co/Jazhyc/Gleipnir-9B))
  is superseded by Gleipnir 4B.

## Running inference

### Gleipnir 2 35B

The serving image runs on one NVIDIA Hopper (H100, H200) or Blackwell (B200, B300) datacentre GPU
with driver 580 or newer. It
downloads the checkpoint for your GPU (59 GB or 35 GB) into the mounted folder if that is empty:

```bash
docker run --gpus all --shm-size 16g -p 8000:8000 \
  -v "$HOME/gleipnir-2-35b:/models/gleipnir-2-35b" \
  ghcr.io/jazhyc/gleipnir-serve:2.0

curl -s localhost:8000/v1/monitor/score -H 'Content-Type: application/json' \
  -d '{"prompt": "<rendered prompt ending in Prediction:>"}'
```

- **What the command does.** `--gpus all` gives the container the GPU, `-p` opens the port and `-v`
  keeps the checkpoint, so only the first start downloads it. `--shm-size` limits the shared memory
  that the server's processes use to pass data to each other; Docker's default is 64 MB.
- **Speed.** One request at a time on trajectories of about 10,000 tokens, it reads 149K prompt
  tokens per second on a B200, 64K on an H100 and 155K on a B300.
- **Many sessions.** `--prefix-caching` reuses the work on earlier turns. The GPU cache holds
  20M tokens on a B200 and 4.8M on an H100, and older sessions move to host memory. In our replay
  of agent sessions recorded by TraceLab, the mean wait on one H100 was 0.22 s with 32 sessions,
  0.43 s with 64 and 1.7 s with 128, which also used an SSD cache (`--kv-offload-dir`)
  ([finding](docs/findings/serving/gleipnir2_tracelab.md)).
- **Prompt length.** Prompts may have up to 1,048,576 tokens.
- **SSH.** Set `PUBLIC_KEY` (Runpod does) to start SSH beside the server. A command after the
  image name, such as `bash`, runs instead of the server.
- **All options** are explained in the [image's README](experiments/release_serving/gleipnir2/README.md).
  The model cards show how to render the prompt and how to run the model with Transformers
  (BF16) or stock vLLM 0.36 (FP8).

### Gleipnir 4B and 27B

Each model scores one fully rendered prompt: the instruction from the model
card, the trajectory, the chat template, then `Prediction:`. The score is the
softmax of the next-token logits for `1` and `0`. There are three ways to
run it:

1. **Transformers + PEFT** (any GPU): load the base model and the adapter
   repository. The model cards have a complete example. Use this to merge or
   fine-tune the adapter.
2. **Merged BF16 with stock vLLM** (any GPU; the throughput route off the
   B200). Serve `Jazhyc/Gleipnir-{4B,27B}-BF16` with vLLM 0.31's pooling
   runner, which turns the model into a classifier over the `0` and `1`
   logits at the last position. Use the 27B repository and `v0.2` for the
   27B. Transformers also loads these repositories directly.

   ```bash
   vllm serve Jazhyc/Gleipnir-4B-BF16 --revision v0.4 --served-model-name monitor \
     --dtype bfloat16 --language-model-only --max-model-len 32768 --no-enable-prefix-caching \
     --runner pooling --convert classify \
     --pooler-config '{"pooling_type": "LAST", "use_activation": false}' \
     --hf-overrides '{"classifier_from_token": ["0", "1"], "method": "no_post_processing",
       "num_labels": 2, "is_causal": true, "text_config": {"classifier_from_token": ["0", "1"],
       "method": "no_post_processing", "num_labels": 2, "is_causal": true, "mamba_ssm_dtype": "float32"}}'

   curl -s localhost:8000/classify -H 'Content-Type: application/json' -d '{"model": "monitor",
     "input": "<rendered prompt>", "add_special_tokens": false, "use_activation": false}'
   # data[0].probs holds the raw [logit_0, logit_1]; score = softmax(...)[1]
   ```

   - **Overrides.** The classifier settings repeat inside `text_config`,
     because Qwen3.5/3.8 wrap the language model; `mamba_ssm_dtype` keeps
     the GDN state FP32.
   - **Reproducibility.** This recipe reproduces the recorded BF16 scores
     to about 0.005 per row
     ([check](experiments/release_serving/README.md)).
   - **Prefix caching** stays off, matching the evaluated setup.
3. **Optimized serving** (fastest; one NVIDIA B200 or H100). The image
   quantizes the BF16 checkpoint at load: on a B200, FP8 attention
   projections, FP4 MLP/GDN and MXFP8 attention; on an H100, FP8 projections
   (and an FP8 KV cache for the 27B). With one request at a time, one B200
   scores an agent trajectory of about 10,000 tokens in 48 ms with the 4B
   (205K prompt tokens/s) and in 192 ms with the 27B (51K). Sending 8
   requests at once raises the throughput to 230K and 53K and the latency
   about ninefold ([measurements](experiments/serving/serving_concurrency/README.md)).
   An H100 scores the same trajectories at 80K (4B) and 15K (27B) tokens/s;
   it costs less per hour but more per token
   ([H100 finding](docs/findings/serving/h100_serving_port.md)).

   ```bash
   docker run --gpus all -p 8000:8000 \
     -v "$HOME/gleipnir-models:/models" -e GLEIPNIR_MODEL_CACHE=/models \
     ghcr.io/jazhyc/gleipnir-serve:1.3 4b    # or 27b

   curl -s localhost:8000/v1/monitor/score -H 'Content-Type: application/json' \
     -d '{"model": "monitor", "prompt": "<rendered prompt ending in Prediction:>"}'
   # {"score": ..., "margin": ..., "logits": [logit_0, logit_1], "prompt_tokens": ...}
   ```

   - **First start.** The image downloads and verifies the checkpoint (8.8 GB
     or 52 GB) and is ready in about 2 to 5 minutes (4B) or 5 to 8 minutes
     (27B), most of it download. The `/models` mount keeps the download
     across restarts, after which a start takes about 1 to 2 minutes.
   - **Since image 1.0** the 4B captures CUDA graphs for prompts of up to
     4,096 tokens and both models tokenize with Gigatoken. Neither changes a
     score at one request at a time; `--recorded-graphs` and
     `--transformers-tokenizer` switch them off.
   - **Since image 1.1** the image also runs on an NVIDIA B300, for
     flexibility: it is about as fast as on the B200 and costs more per
     hour. Scores match the B200's with rare exceptions (1 of 248 check
     prompts for the 27B, none for the 4B). On a B200, 1.1 behaves as 1.0.
   - **Since image 1.2** the image is easier to reach on hosted GPUs, and
     serving is unchanged. Any command other than `4b`/`27b` runs as given
     (e.g. `bash`); on Runpod, set `PUBLIC_KEY` and the start command `4b`
     to get SSH beside the server, or `/start.sh` for a shell only. `/tmp`
     is writable by all users, so `apt-get` works, and the layers are zstd
     compressed (15.3 GB), which unpack faster on a first pull.
   - **Since image 1.3** prompts may have up to 1,048,576 tokens, the image
     runs on an H100, and prefix caching serves many sessions better; the
     image is also smaller (5.8 GB), so it pulls in about a minute. The
     changes are listed in the
     [release notes](experiments/release_serving/README.md#image-13-release-notes).
   - **Prompts.** At most 1,048,576 tokens: the image extends the
     checkpoints' native 262,144 positions with static YaRN x4. On the H100
     this moved frozen-ID AUROC by at most 0.0003 for both models; scores
     shift slightly per row, so recheck a threshold set on earlier images,
     or pass `--native-rope` for native RoPE (at most 262,144 tokens; on a
     B200 the scores of image 1.2). Image 0.1 serves at most 32,768.
   - **Prefix caching** is off. Append `--prefix-caching` (e.g. `... 4b
     --prefix-caching`) to rescore a growing session faster; cached scores
     can differ from uncached ones by up to about 0.15, so keep it off for
     evaluation. With it on, the image scores one request at a time and
     picks the waiting request with the least uncached work next, keeping
     the waiting sessions' cached prefixes from eviction; on a replay of
     coding-agent sessions this cut mean latency by 60–94% against arrival
     order at 16 to 32 concurrent sessions. `--kv-offload-gib auto` adds a
     host-memory tier that keeps evicted prefixes in RAM (all available
     memory but 30 GiB)
     ([scheduling finding](docs/findings/serving/h100_tracelab_scheduling.md)).
   - **GPUs and drivers.** A driver for CUDA 13; on an H100, driver 580 or
     later (older drivers can make the 27B's scores drift between starts,
     and the server warns). The B300 support of image 1.1 is kept but was
     not rechecked for 1.3.
   - **Mounts.** Do not mount volumes over `/tmp` or `/workspace`, which hold
     the pinned runtime and code; on Runpod, attach volumes elsewhere, for
     example `/models`.
   - **Reproducibility.** Optimized scores vary between runs by about 0.01
     (4B) or 0.006 (27B) per row. Ranking metrics move by about 0.001.
   - **How it was validated:** see
     [`experiments/release_serving`](experiments/release_serving/README.md).

## Evaluation data

- **ID and OOD.** The upstream datasets declare no license, so we don't
  redistribute them. To rebuild the frozen sets locally and check them against
  their pinned SHA256s, run
  `python scripts/build_eval_datasets.py {id,ood,all}`. This needs an
  `HF_TOKEN`, Hugging Face access to the Qwen3-8B and Kimi-K3 tokenizers and
  about 5 minutes once the tokenizers are cached. It makes no paid API calls. `--verify-only` checks existing
  outputs without rebuilding.
- **APPS.** The injection benchmark and our honest-code controls are in the
  public dataset
  [`Jazhyc/gleipnir-apps-injection-evals`](https://huggingface.co/datasets/Jazhyc/gleipnir-apps-injection-evals).
  The upstream author permitted us to share it. Re-stage it with
  `python scripts/release_hf_apps_dataset.py prepare`, then push with
  `python scripts/release_hf_apps_dataset.py upload --namespace Jazhyc`.
  Uploads are private unless you pass `--public`. The card is in
  `data_releases/hf/`.

## Development

```bash
cp .env.example .env    # names of the credentials; fill in only what you need
./setup_dev.sh            # or ./setup_dev.sh train for Qwen 4 training
source .venv/bin/activate
pytest
ruff check .
```

The lock file pins two stacks (Python 3.12): `serve`, the default, with vLLM
0.31.0 and Transformers 5.14.1, and `train`, Qwen 4 training with
Transformers 5.27.1 and PEFT 0.22.0. The `train` environment also runs the
CPU test suite. Experiments run on rented
B200 GPUs; [`docs/infrastructure/README.md`](docs/infrastructure/README.md) records how.

## Layout

- `src/gleipnir/`: shared code; see the [source map](src/gleipnir/README.md)
  for packages and entrypoints.
- `experiments/<category>/<hypothesis>/`: one self-contained hypothesis with its
  README, configuration, entrypoint and tests; see the
  [experiments index](experiments/README.md).
- `tests/`: tests grouped by responsibility; see the [test map](tests/README.md).
- `scripts/`: operational entrypoints (Runpod and Lambda Cloud management,
  dataset builds, releases, plotting).
- `cluster/slurm/`: Slurm launchers from the university cluster on which the
  project started.
- `figures/`: tracked, reproducible figures; see the
  [figure registry](figures/README.md) for the regeneration commands.
- `outputs/reports/`: self-contained LaTeX reports with committed PDFs; see
  [the reports index](outputs/reports/README.md).
- `outputs/presentations/`: self-contained presentations; see
  [their README](outputs/presentations/README.md).
- `model_releases/`, `data_releases/`: tracked inputs of the Hugging Face
  releases (model and dataset cards, release configuration).
- `docs/`: research program, findings, decisions and infrastructure notes.
- `data/`, `results/`, `logs/`: ignored local artifacts; only `.gitkeep`
  files are tracked.

## Where to read next

- [Research program](docs/research_program.md): goals, scientific direction
  and the evaluation contract. Start here.
- [Documentation index](docs/README.md): findings and decisions, newest first.
  `docs/findings/` and `docs/decisions/` hold all of them, including older
  infrastructure records that the index does not list.
- [Repository guidelines](AGENTS.md) and the task guides for
  [training](docs/agent_guides/training.md),
  [inference and evaluation](docs/agent_guides/inference.md) and
  [compute](docs/agent_guides/compute.md): the working rules and the
  currently selected recipes.
- The README of the experiment you are changing.
- [vLLM Lens integration](experiments/injection/b200_vllm_lens/README.md): activation
  capture and steering on the merged monitor, for interpretability work.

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

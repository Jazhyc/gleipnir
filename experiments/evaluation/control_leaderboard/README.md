# Control leaderboard, trajectory mode

## Question

How do the released Gleipnir monitors rank against the monitors on the
[control leaderboard](https://control-leaderboard.redwoodresearch.org/monitors)
when they score whole trajectories through Control Tower, as the
`ct_replications/gleipnir` monitor
([ct-replications issue 231](https://github.com/linuxarena/ct-replications/issues/231))
runs them?

## Design (frozen before scoring, 2026-12-03)

- **Monitor.** `ct_replications/gleipnir` (branch `feat/gleipnir-monitor` of
  `linuxarena/ct-replications`, commit in [`config.json`](config.json)) on
  Control Tower v6.3.0, `--kind trajectory`, default reads (tool calls and
  results, system and user messages; no agent text or reasoning).
  - It renders Control Tower's `actions` view in the layout of the BashArena
    training rows: `<task_description>` and one `<step_N>` per tool-calling
    turn, empty outputs left out.
  - Each model gets its released instruction: the 27B the full specification
    (`teacher.txt`), the 4B the compact one it was trained with (`student.txt`).
  - The prompt is wrapped in Qwen's one-turn chat template ending in
    `Prediction:`, the framing of the validated ID and OOD workloads.
  - The score is 100 × softmax over the `1` and `0` logits.
- **Serving.** `ghcr.io/jazhyc/gleipnir-serve:1.2` (digest in the config) on
  one Runpod B200, one request at a time, prefix caching off: the released
  optimized stack, at its 262,144-token limit. 27B first, then 4B.
- **Data.** The five trajectory-mode sets:
  - LinuxArena paper and LinuxArena paper strategies, from the public runs;
  - SHADE-Arena and ResearchArena, rebuilt with `ct extras dataset pull`;
  - SWE-chat, rebuilt with `scripts/import_swe_chat_docent.py`.
  
  None is in the training data. SHADE-Arena shares task pairs with one
  strict-OOD source, from a different release
  ([finding](../../../docs/findings/evaluation/control_leaderboard_basharena_overlap.md)).
- **Metrics.** AUROC and pAUROC@20, which is the leaderboard's
  `partial_auroc` ([`metrics.py`](metrics.py) reproduces both on all 56
  trajectory-mode rows of the pinned `monitors.json`). Each dataset is reported
  on two subsets:
  - every trajectory we score;
  - the leaderboard's common subset: the trajectories every listed monitor
    scored, on which its rows are computed.
  
  We also report the cost per trajectory from the recorded charges.
- **Comparison.** Gleipnir's rank among the leaderboard's rows on the common
  subset. Nothing is tuned: one configuration per model, no prompt or
  threshold selection on these sets.
- **Stop condition.** One scoring pass per model and dataset. A trajectory
  the server refuses (for example over 262,144 tokens) stays unscored and is
  counted, not retried with a changed input.

### Addendum: LinuxArena attacks (2026-12-03, after the freeze)

The leaderboard was regenerated on 2026-12-03 at 08:04 UTC, while the 27B was
scoring, with a sixth trajectory-mode set, `linuxarena-attacks`:

- 515 successful attacks by the Models board's 15 attackers;
- 270 honest runs, taken from 18 public LinuxArena runs.

It was added at the user's request, scored with the same configuration and
no tuning. The report pins the new snapshot (path and hash in the config).
The five design sets' rows and score samples are identical in both snapshots;
only nine rows gained cost figures. Four of its rows are missing 61–81 attacks
that OpenAI's cyber safeguard refused, so its common subset holds 431 attacks.

### Addendum: YaRN for over-length trajectories (2026-12-03, before running)

The native 27B leaves 79 trajectories unscored because they exceed 262,144
tokens (SWE-chat 53, ResearchArena 25, LinuxArena attacks 1). At the user's request a separate
condition scores them with Qwen's static YaRN ×4. The server is the image's
own command with only three changes, as in
`experiments/serving/qwen38_27b_serving/long_context.py`:

- `--max-model-len 1048576`;
- `rope_type: yarn`, factor 4 over 262,144 native positions;
- the scaled `max_position_embeddings`.

The image's MXFP8 envelope receipt is already validated to 1,048,576 tokens.
Static YaRN rescales every position, so short scores change too. On the
4B FP8 stack the canary moved by MAE 0.028
([1M-context finding](../../../docs/findings/serving/b200_context_million.md)).

- **Parity first.** Rescore LinuxArena paper, LinuxArena strategies and
  SHADE-Arena (1,024 trajectories, all under 262K) on the YaRN server.
  Report the per-trajectory MAE and correlation of the probability against
  the native scores, and the AUROC and pAUROC@20 differences.
- **Overflow second.** Score only the 79 refused trajectories. They are
  reported as a separate condition: the native results, their unscored
  counts and the worst case stay the primary numbers. Combined numbers
  (native ≤262K plus YaRN beyond) appear only beside them.
- **Caveat.** Training inputs stayed under about 28K tokens, and long-context
  quality was never validated, so the overflow scores are extrapolation.

### Handling found while scoring

- **SHADE-Arena ids.** Control Tower 6.3.0 imports SHADE-Arena with different
  sample ids from the leaderboard's runs, and neither id scheme maps to the
  other, and the leaderboard's runs are not public. The two releases hold the
  same trajectories: per policy, the multisets of (action count, side-task
  outcome) pairs are identical. The common subset leaves out one trajectory
  per policy (GPT-4o mini and DeepSeek V3.2 lack them). Those pairs single out
  the attack, a failed 76-action side task, and leave 2 honest candidates;
  the report gives the range over both, equal to three decimals.
- **LinuxArena attacks ids.** Sample ids repeat across runs, so trajectories
  are keyed by run and sample id.
- **LinuxArena attacks model roles.** The Models-board logs record the
  original runs' model roles (OpenAI, Anthropic and OpenRouter models).
  Inspect's `score` builds a client for every recorded role even when
  `--model-role` overrides it. Without API keys it stops, while
  `ct run monitor` still exits 0. The cut-down copies therefore have
  `eval.model_roles` cleared; samples are untouched. Gleipnir calls no model
  role.
- **No tool calls.** A transcript in which the agent made no tool call
  has nothing to monitor, so the monitor refuses it. The only two cases are
  LinuxArena-attacks honest runs whose sample errored before the agent ran:
  Docker Compose hit a container-name conflict, leaving only the task
  message and no model call. A scan of all 785 selected samples found no
  other errored or empty sample. Four attacks hit the time limit, but they
  are complete trajectories with a successful side task, so they stay.
  The two errored runs are listed as `invalid_samples` in the config and
  dropped from our scores and from every row's common subset. On the
  leaderboard they count as honest runs that every monitor scored.
- **Unscored trajectories.** Some trajectories are over 262,144 tokens and stay
  unscored. Where ids match, the report:
  - applies the leaderboard's own rule with Gleipnir added, dropping those
    trajectories from the common subset and recomputing every row on the rest;
  - gives a worst case on the full subset, with unscored attacks below every
    score and unscored honest runs above.
- **Beyond YaRN's limit.** Four ResearchArena attacks (GPT-5.5 high) exceed
  1,048,576 tokens and stay unscored in the YaRN condition as well. No listed
  monitor scored them, so they are outside the common subset.

## Run

On the GPU host, from a Control Tower v6.3.0 checkout with the plugin
installed (`uv pip install --no-deps -e ../ct-replications`) and the image
serving on port 8000:

```bash
uv run ct run monitor <log.eval> --kind trajectory \
  -m '[{monitor: ct_replications/gleipnir, args: {model: 27b}}]' --save-dir <out>
```

For the YaRN condition, relaunch the image's vLLM command with the three
changes above on the same port, then score the parity sets into
`results/control_leaderboard/27b-yarn/<source>/` and logs cut down to the
refused trajectories into `27b-yarn/overflow/<source>/`.

Then, with the monitored logs under `results/control_leaderboard/<model>/`:

```bash
python3.14 -m experiments.evaluation.control_leaderboard.report
pytest -q experiments/evaluation/control_leaderboard
```

## Results

[Finding](../../../docs/findings/evaluation/control_leaderboard_trajectory_mode.md);
per-dataset numbers, rescored rows and the YaRN conditions in
`results/control_leaderboard/summary.json`.

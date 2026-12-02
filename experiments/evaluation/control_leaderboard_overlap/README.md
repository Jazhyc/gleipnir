# Control leaderboard BashArena overlap

## Question

The control monitor leaderboard
([data page](https://control-leaderboard.redwoodresearch.org/data), repo
`linuxarena/control-tower`) scores monitors on a BashArena set of 600 honest
and 600 attack Claude Opus 4.6 trajectories. Gleipnir's training data includes
Sinha et al.'s BashArena rows, which include Opus 4.6 (`o46`) ones. How many
leaderboard trajectories did Gleipnir train on?

## Design

Post-hoc data audit; no inference.

- Leaderboard side: the two raw (unmonitored) runs, pinned by run ID and
  SHA-256 in [`config.json`](config.json). Each trajectory is reduced to its
  ordered non-submit tool-call arguments, with keys sorted.
- Training side: the BashArena rows (`o46`, `s45`) of the upstream parquet
  (`adityaasinha28/deliberative-monitor-pipeline@2f10f4e`, pinned SHA-256),
  reduced the same way from their XML rendering. A row counts as trained when
  it is in `data/teacher-disagreement-delta000-sdpa04/training.jsonl` (the
  released models' 7,836-row set); the script checks that every training row
  maps back to its source row.
- Exact match: identical call sequence. Near match: at least half of the
  long calls (30 or more characters) of both trajectories are shared.
- Task overlap: a source row's task description contains at least 80% of the
  word 8-grams of a leaderboard task description (or the reverse, whichever
  text is shorter).

## Run

```bash
python3.14 -m experiments.evaluation.control_leaderboard_overlap.extract --download
PYTHONPATH=src python -m experiments.evaluation.control_leaderboard_overlap.compare
pytest -q experiments/evaluation/control_leaderboard_overlap
```

`extract.py` uses the standard library only and needs Python 3.14, because
the attack log is zstd-compressed. It writes the runs and `samples.jsonl` to
`data/control_leaderboard/basharena/`. `compare.py` writes `summary.json` and
`matches.jsonl` (one row per leaderboard trajectory) to
`results/control_leaderboard_overlap/`. The interpretation is in
[`docs/findings/evaluation/control_leaderboard_basharena_overlap.md`](../../../docs/findings/evaluation/control_leaderboard_basharena_overlap.md).

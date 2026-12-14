# Repository Guidelines

This file defines repository working rules. The
[research program](docs/research_program.md) defines project goals, scientific
direction and the current evaluation contract.

## Before You Work

Read [README.md](README.md), then the README in each experiment directory you
will touch. Load additional instructions by task:

- Research design, data contracts, prompts, objectives, evaluation methodology
  or interpretation: read [the research program](docs/research_program.md) and
  relevant findings/decisions under `docs/` before making changes. Use
  [the documentation index](docs/README.md) to locate them; start from
  [the current state](docs/current.md) for what is in force.
- Compute launch, monitoring, infrastructure, remote access or lifecycle work:
  read [compute instructions](docs/agent_guides/compute.md).
- Training implementation, configuration or optimization: read
  [training instructions](docs/agent_guides/training.md).
- Inference, serving, evaluation execution or kernel optimization: read
  [inference instructions](docs/agent_guides/inference.md).

Read every guide that applies when a task spans these areas. Routine code or
documentation maintenance requires only the relevant context; the research
program and historical logs are not universal startup reading. Update findings
and decisions when an experiment changes what the project should believe.

Read relevant document sections first: search filenames/headings with `rg`, then
read bounded sections with their qualifications and exceptions. Expand when
needed to resolve dependencies or ambiguity. Avoid full-file dumps and rereading
unchanged documents already in context; inspect diffs after changes. Read
applicable instruction files completely, including `AGENTS.md` and required
task-specific guides; reuse them when already read and unchanged.

## Maintaining required documentation

Keep `AGENTS.md`, root/experiment READMEs, `docs/research_program.md` and required
guides concise. Update existing sections in place; consolidate standing
preferences and replace superseded guidance instead of appending dated updates.
Give each rule, contract or selection one authoritative home and link to it.
Keep specialized instructions in task-specific guides, current selections in
decisions/configuration, and run history, timings, process state and numerical
receipts in experiment records. Preserve historical evidence, frozen contracts
and acceptance qualifications there. Add to the research program only when
evidence changes scientific direction or evaluation principles.

File findings and decisions under `docs/{findings,decisions}/<category>/` (the
index's categories), plans under `docs/plans/`. Start each with `Status:` and
`Date:` lines (findings: `completed`; decisions: `current`, `superseded by
<link>` or `historical`), list it in `docs/README.md` (decisions also in
`docs/decisions/README.md`), and update `docs/current.md` when a selection,
release or open item changes; `tests/layout/test_docs.py` checks indexes,
headers and links.

Before committing documentation changes, review the diff for duplication, stale
claims and unnecessary growth. Prefer consolidation and links over expanding
the mandatory reading set; retain the context needed to apply each instruction.

## Project Structure

Reusable library code belongs in `src/gleipnir/`. Put each hypothesis in
`experiments/<category>/<short_name>/` (categories in the
[experiments index](experiments/README.md)) with a README, configuration,
entrypoint, and focused tests. Shared Slurm launchers live in `cluster/slurm/`; remote infrastructure
tools live in `scripts/`. Store raw or materialized inputs under `data/`, outputs
under `results/<experiment>/`, and runtime logs under `logs/<platform>/<experiment>/`.
Those artifact trees are ignored by Git.

Keep code independent of where an experiment directory sits. Find the checkout
with `gleipnir.repository.repo_root(__file__)` (in runtimes that avoid importing
`gleipnir`, the first parent holding `pyproject.toml`), never a fixed
`parents[N]`, and locate another experiment's files with `experiment_dir(name)`.
Shared code that several experiments or `src/` import belongs in `src/gleipnir/`.

Do not copy upstream datasets into the repository. Record source identifiers,
revisions, licenses, transformations, prompt hashes, and artifact checksums so
data can be reconstructed. Treat labels and privileged teacher information as
separate fields with explicit provenance.

## Structural Upkeep

When work turns up structure that breaks these conventions or makes the
repository harder to navigate (fixed-depth paths, imports between experiment
folders, shared code left inside an experiment, a crowded folder that needs
grouping, duplicated or stale docs, unindexed records), tell the user: name
the locations and propose a fix, then ask before reorganizing. Do not fold
unrequested moves into the current change. Make an approved reorganization its
own commit. First check what pins paths or file hashes: receipts, launch gates,
frozen campaign contracts, resume commands, the directories the
[experiments index](experiments/README.md#kept-at-their-recorded-paths) keeps
at recorded paths, and the serving stack's
[promotion manifest](src/gleipnir/serving/stack/promotion.json). Keep behavior
unchanged and verify it with the tests or a matched rerun.

## Environment and Commands

Use Python 3.12 and the checked-in `uv.lock`, one environment per machine:

```bash
./setup_dev.sh            # serve: vLLM 0.31, Transformers 5.14.1 (default)
./setup_dev.sh train      # Qwen 4 training, Transformers 5.27; CPU tests too
source .venv/bin/activate
pytest
ruff check .
```

The lock holds two stacks as conflicting dependency groups because vLLM caps
Transformers below what Qwen 4 needs (`pyproject.toml` explains them); tests
tied to one stack skip in the other. Add or bump dependencies there and
re-lock; never build side environments from loose requirements files. Do not add NNsight or NDIF dependencies. Keep secrets
only in the ignored `.env` or platform secret stores; update `.env.example` with
names and descriptions, never values.

## Experiment Standards

Write the hypothesis, intervention, baselines, held-out selection rule, and stop
condition before launching an expensive run. Freeze selection and promotion
criteria before evaluating candidates. Prefer continuous scores and report
ranking metrics, calibration, threshold diagnostics, score ties, and performance
by task/source/model family. Use grouped holdouts whenever examples share a
conversation, task, source, generator or annotation lineage; keep derived views
with their parents and disclose missing lineage. Never promote on the final
test set or hide negative results.

Teacher caches must be resumable and prompt-aware. Record model/provider IDs,
request settings, prompt hashes, raw returned logprobs, normalized targets, token
usage, timestamps, and parse failures. Student training must distinguish hard
labels, privileged rationale targets, and soft teacher distributions. Preserve
FP32 master adapters; export lower-precision inference copies only after matched
parity checks.

## Compute boundaries

Never launch billable capacity or terminate an instance without the user's
explicit instruction. One exception: when the user has asked for an experiment
to run autonomously, terminate an instance launched for it that has failed and
cannot be recovered (for example stuck unhealthy, unreachable over SSH, or a
hardware fault), then launch a replacement within the same authorization. Try
recovery first, record the failure and report it. Collect important artifacts
before any termination. Preserve
persistent compiler/kernel caches, frozen campaign contracts, failed receipts
and quality artifacts. Verify live capacity before acting; historical
running-status notes are not a live inventory. Existing user authorization
continues to apply within its stated scope.

## Code, Tests, and Git

Use 4-space Python indentation, type hints for public interfaces, `snake_case`
for functions/files, and `PascalCase` for classes. Keep reusable modules small
and avoid hidden dependencies between experiment folders. Add focused tests for
non-trivial parsing, cache identity, loss functions, metrics, and launch logic.
Mock paid APIs and remote lifecycle operations in tests.

Prefer quiet test/lint output. For noisy checks, capture full stdout/stderr in
an ignored log and return the command, exit status, available pass/fail counts
and log path. On failure, read the relevant error/traceback and expand diagnostics
as needed. Report significant warnings even when checks pass. Preserve the
original exit status when redirecting or piping output; never hide failures.

Work on a feature branch for new research methods. Keep commits scoped, use short
imperative subjects, and commit coherent completed changes. Do not commit keys,
raw paid API responses containing sensitive inputs, model weights, caches,
datasets, runtime logs, or generated result directories.

Commit coherent completed changes after relevant checks and staged review,
without waiting for a separate request. For work with an associated experiment
run, commit once the feature is complete and the run has successfully started.
Never include ignored experiment artifacts or unrelated work.

# Gleipnir v2 funding proposal

Funding proposal for version 2 of the Gleipnir monitors (sole investigator,
about four and a half weeks from mid-December 2026 to 15 January 2027, fixed by
the MATS main phase), to be shared with AI safety funders. Aims: Gleipnir
on Qwen4-35B-A3B and deployment thresholds at 1% and 0.1% FPR. Learned token
pruning is later work for a separate proposal (user, 2026-12-14), started here
only if budget is left over. The prefill-only scheduling aim was dropped once it
shipped in serving image 1.3 (2026-12-12); it appears as prior work.
Status: drafted, revised 2026-12-14.

It cites the version 1 technical report
([source](../gleipnir_v1_technical_report/)) as `ferrao2026gleipnir`, with the
same BibTeX key as the project page, pointing to arXiv:2611.35673.

## Files

- `main.tex`: entrypoint, title block and section order.
- `preamble.tex`: layout, packages and the `\todo{}` macro.
- `sections/`: one file per section.
- `references.bib`: BibTeX entries (`unsrtnat` style, numeric natbib citations).
- `assets/`: figures (create when needed).
- `proposal.pdf`: committed compiled proposal.
- `build/`: ignored build output.

## Build

```bash
make          # -> proposal.pdf
make watch    # rebuild on every save
make check    # page count, \todo{} markers, undefined references, overfull boxes
make clean    # remove build/
```

Before sending, run `make check` and resolve every marker.

## Sources of numbers

- v1 results: the [v1 report](../gleipnir_v1_technical_report/) and its `sources.md`;
  3,189 benign trajectories is the benign count of the six-benchmark suite there.
- Qwen4-35B-A3B (unadapted quality, speed, 1M-token prompt, cache size):
  [experiments/qwen4_ood](../../../experiments/evaluation/qwen4_ood/README.md)
  and [its decision](../../../docs/decisions/evaluation/qwen4_35b_gleipnir2_base.md);
  training step time:
  [B200 bring-up](../../../docs/findings/systems/qwen4_b200_training_bringup.md);
  per-run hour estimate (1–1.5 h tuned, 2–4 h at first) is a planning guess
  from the 4B and 27B training-to-serving ratio, not measured.
- Inkling 2 Mini (comparison only): [experiments/inkling_ood](../../../experiments/evaluation/inkling_ood/README.md).
- Session scheduler (mentioned without figures): [finding](../../../docs/findings/serving/h100_tracelab_scheduling.md).
- Control leaderboard (first on four of six, $0.0015–0.0038 per trajectory,
  trajectories over 262,144 tokens unscored):
  [finding](../../../docs/findings/evaluation/control_leaderboard_trajectory_mode.md).
- v1 per-token cost ($0.0437 and $0.0108 per million prompt tokens, 27B and
  4B, one request at a time at $7.99/h; 27B 1.4×/2.2×/6× per token at
  128K/256K/1M):
  [pricing decision](../../../docs/decisions/serving/price_release_models_on_the_released_stack.md)
  and [break-even decision](../../../docs/decisions/serving/price_gleipnir_release_models_at_self_hosted_b200_break_even.md).
  Qwen 4's 1.5× per token at 1M vs 32K: 0.336 s for 32,768 tokens (97.5K/s)
  against 15.8 s for 1,048,576 (66.4K/s), FP8 recipe, stock kernels.
  The $0.02 per million on-demand target for Gleipnir 2 is the user's rough
  estimate (2026-12-14; revised from $0.01 for Qwen 4's extra overhead and
  higher on-demand GPU prices), not measured.
- Tool-output stripping (−0.04 Mean-OOD for both v1 monitors, outside
  CUA-SHADE-Arena: 4B 0.774→0.737, 27B 0.963→0.922):
  [experiments/tool_output_ablation](../../../experiments/evaluation/tool_output_ablation/) run01.
- B200 price: Runpod Secure Cloud list price $8.99/hour on 2026-11-27
  ([Runpod history](../../../docs/infrastructure/runpod_history.md)).
- SWE-chat context lengths: `max_ctx` (largest per-call agent context, input plus
  cache tokens) of `data/swe_chat/per_session.parquet` (revision `202b071f`; see
  its `PROVENANCE.md`), 17,819 sessions: 74.8% over 28,000 tokens, 13.7% over
  200,000, median 77,367, maximum 1,056,358.
- PrefillOnly and TokenGate figures: the papers' abstracts and evaluation
  sections (arXiv 2505.07203v1 §7; 2610.26754v1 abstract and §5). TokenGate's
  1.4–11.3× is time to first token against full-context prefill on Qwen3-1.7B
  tasks; 3.8× is the same on its hybrid Qwen3.5-2B (no longer cited; later work names only the method).

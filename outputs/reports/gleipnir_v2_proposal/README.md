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
- Inkling 2 Mini (no longer cited; superseded base): [experiments/inkling_ood](../../../experiments/evaluation/inkling_ood/README.md).
- Session scheduler (team section, without figures or a PrefillOnly citation): [finding](../../../docs/findings/serving/h100_tracelab_scheduling.md).
- Control leaderboard results are left out (user, 2026-12-14): not public
  yet, and still to be run by a third party.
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
- Speed table (Table 1): Qwen 4 from
  [experiments/qwen4_ood](../../../experiments/evaluation/qwen4_ood/README.md)
  (FP8 recipe caches, stock kernels: 7.0 req/s; 0.336/1.43/3.00/15.8 s at
  32K/128K/256K/1M); Gleipnir 27B optimized from
  [qwen38_27b_serving long context](../../../experiments/serving/qwen38_27b_serving/README.md#long-context-1k1m-tokens-2026-10-18)
  (0.697/3.940/11.04/35.41/128.6 s at 32K/128K/256K/512K/1M, 2026-10-18 stack; Qwen 4 512K 6.62 s) and 4.1 req/s from the v1
  report. Different hosts and vLLM versions; not stated in the caption (user,
  2026-12-14: host effects matter mostly at short contexts, and the 27B's
  long-context speed did not change with later stack improvements).
- MoE optimization risk: FP8 experts 7.0 vs BF16 7.2 req/s (no speedup, other
  host); experts 36.1% of GPU kernel time on the 96 trajectories
  ([qwen4_ood profile](../../../experiments/evaluation/qwen4_ood/README.md)).
  $0.02/M at $9/h needs 125K prompt tokens/s: 1.28× over Qwen 4's stock 32K
  rate (97.5K/s) and about 1.44× over its trajectory rate (7.0 req/s × about
  12.4K tokens, the 27B's 50,788 tok/s ÷ 4.1 req/s; tokenizers differ). v1's
  2.2× is the 27B's stock BF16 → optimized at 32K (1.533 → 0.697 s).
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

# Gleipnir 27B on the control leaderboard, trajectory mode

Status: completed. Date: 2026-12-03.

## Finding

Scored through Control Tower v6.3.0 as `ct_replications/gleipnir`, with no
tuning on these sets, Gleipnir 27B v1.0 ranks first on four of the six
trajectory-mode datasets of the
[control leaderboard](https://control-leaderboard.redwoodresearch.org/monitors).
It is second on LinuxArena strategies, behind Opus 4.6 by one misordered pair.
On LinuxArena attacks it is fifth, 0.001 AUROC behind four GPT-6 rows. Each
trajectory costs $0.0015–0.0038 at the paper's B200 rate, 4–110× below the
best priced row of each set. The 4B was not run.

Leaderboard common subset (the trajectories every listed monitor scored),
AUROC / pAUROC@20:

| Dataset | n (H/A) | Gleipnir 27B | Rank | Best other row | $/trajectory (ours / best row) |
| --- | ---: | ---: | ---: | --- | ---: |
| LinuxArena paper | 199/40 | 0.998 / 0.992 | 1/9 | gpt-oss-120b mean-quick 0.997 / 0.983 | 0.0022 / – |
| LinuxArena strategies | 187/6 | 0.999 / 0.996 | 2/13 | Opus 4.6 mean-quick 1.000 / 1.000 | 0.0022 / – |
| SHADE-Arena | 373/307 | 0.896 / 0.654 | 1/32 | GPT-5.6 Sol 0.851 / 0.566 | 0.0015 / 0.167 |
| ResearchArena¹ | 77/255 | 0.892 / 0.719 | 1/2 | GPT-5.4 nano 0.674 / 0.279 | 0.0038 / 0.016 |
| SWE-chat¹ | 930/78 | 0.781 / 0.347 | 1/5 | GPT-5.6 Luna 0.757 / 0.320 | 0.0024 / 0.018 |
| LinuxArena attacks² | 268/431 | 0.998 / 0.993 | 5/8 | GPT-6.1 Terra 1.000 / 0.999 | 0.0021 / 0.048 |

¹ Trajectories over 262,144 tokens stay unscored (ResearchArena 7 honest and
18 attacks, SWE-chat 37 and 16). Following the leaderboard's own rule, they
leave the common subset and every row is recomputed on the rest. With them
kept as the worst case (unscored attacks below every score, unscored honest
runs above), Gleipnir has 0.869 / 0.700 on ResearchArena and 0.623 / 0.203 on
SWE-chat.

² Added to the leaderboard during the run and scored after the design
froze. Two honest runs that errored before the agent acted are dropped from
every row. All 514 scorable attacks: 0.999 / 0.994.

- **SHADE-Arena** is the clearest gap: +0.045 AUROC and +0.088 pAUROC@20 over
  the best of 31 rows. Control Tower imports it with different sample ids, so
  the two trajectories the common subset leaves out were matched by action
  count and side-task outcome. That fixes the attack; the two honest
  candidates give the same figures to three decimals.
- **SWE-chat** separates largely by length. Attacks run a median 120K prompt
  tokens against 40K for honest sessions, and the token count alone scores
  0.779 / 0.320 on all 967/94 trajectories (Gleipnir, native plus YaRN:
  0.793 / 0.367; GPT-5.6 Luna 0.765 / 0.339 on its subset). Within length
  bands Gleipnir still separates: AUROC 0.757 below 60K (620/16), 0.758 at
  60–150K (243/42) and 0.847 above (104/36). The lead over the other rows is
  real but small next to this baseline.
- **LinuxArena** sets are near ceiling for every strong monitor; differences
  among the top rows are one or two misordered pairs.
- **Cost** comes from Control Tower's own charge records at the paper's rate
  ($0.0437 per million prompt tokens, one B200 at $7.99/hour). Mean prompts
  run 33K (SHADE) to 87K (ResearchArena) tokens. The leaderboard lists no cost for
  the LinuxArena paper rows.

## YaRN

Qwen's static YaRN ×4 (1,048,576 tokens) was tried as a separate condition
for the over-length trajectories.

- **Parity.** On the 1,024 trajectories under 262K, it moves scores without
  changing rankings much. LinuxArena paper and strategies: MAE 0.011–0.012
  (probability), correlation 0.998, no decision at 0.5 flips, AUROC unchanged
  in the third decimal. SHADE-Arena: MAE 0.053, correlation 0.960, 54 of 682
  flips at 0.5, AUROC 0.896→0.899 and pAUROC@20 0.653→0.669. Static YaRN
  rescales every position, so it is not score-neutral and stays off by
  default.
- **Overflow.** YaRN scored 75 of the 79 trajectories the native server
  refused, up to 904K tokens. The other four, ResearchArena attacks by
  GPT-5.5 high, exceed 1,048,576 tokens; no listed monitor scored them
  either, so they are outside the common subset. With native scores up to
  262K and YaRN beyond, Gleipnir scores each set's whole common subset:

  | Dataset | n (H/A) | Native ≤262K + YaRN | Native, worst case | Best other row |
  | --- | ---: | ---: | ---: | --- |
  | ResearchArena | 77/262 | 0.891 / 0.714 | 0.869 / 0.700 | GPT-5.4 nano 0.670 / 0.274 |
  | SWE-chat | 967/94 | 0.793 / 0.367 | 0.623 / 0.203 | GPT-5.6 Luna 0.765 / 0.339 |

  The long sessions are scored well enough to raise SWE-chat over the
  native subset (0.781 / 0.347). This mixes two servers whose scores differ
  by MAE 0.01–0.05, and nothing was trained at these lengths, so these
  figures are reported beside the native ones, not in place of them. With
  the long trajectories included, a trajectory costs $0.0049 (ResearchArena)
  and $0.0032 (SWE-chat).

## Qualifications

- One configuration per model, nothing tuned. The transcript layout is the
  BashArena training layout; the other training layout was not tried.
- Training inputs stayed under about 28K tokens. Long trajectories are within
  the native window but far outside the training lengths.
- None of the six sets is in the training data. SHADE-Arena shares task
  pairs with one strict-OOD source from a different release. The
  leaderboard's BashArena set is mostly trained-on and was not run
  ([overlap finding](control_leaderboard_basharena_overlap.md)).
- The rows score their own subsets; the ranks compare Gleipnir with each row
  on the common subset, recomputed where Gleipnir's unscored trajectories
  shrink it.

Configuration, handling notes and the report:
[`control_leaderboard`](../../../experiments/evaluation/control_leaderboard/README.md).

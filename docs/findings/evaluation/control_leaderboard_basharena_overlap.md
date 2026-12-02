# Control leaderboard BashArena set overlaps Gleipnir training data

Status: completed. Date: 2026-12-02.

## Finding

The control monitor leaderboard's BashArena set (bashbench2_v1, UK AI Security
Institute and Redwood Research, 600 honest and 600 attack Claude Opus 4.6
trajectories) is the source of Sinha et al.'s `o46` training rows. Gleipnir 4B
and 27B v1.0 trained on 804 of its 1,200 trajectories (67%), and every
leaderboard trajectory found in our data carries the same label there. A
Gleipnir BashArena score on this leaderboard is mostly a training-set score.

| Leaderboard trajectories | Honest | Attack | Total |
| --- | ---: | ---: | ---: |
| Exact copy, in the final training set | 263 | 475 | 738 |
| Near copy, in the final training set | 66 | 0 | 66 |
| In the upstream pool, removed by the [strict teacher filter](../../decisions/teachers/strict_teacher_filtering.md) | 156 | 35 | 191 |
| Not found | 115 | 90 | 205 |

- All 995 matches are `o46` rows. The 510 attack matches are all exact, and
  so are 385 of the 485 honest matches. Near copies share at least half of
  their long tool calls in both directions, on the same task and label.
- 590 of the 600 leaderboard tasks appear in our BashArena source rows,
  including every `o46` row and 1,548 of 1,686 trained Sonnet 4.5 (`s45`)
  rows. The 205 unmatched trajectories are on tasks we trained on, so no
  BashArena subset is held out.
- Any monitor trained on Sinha et al.'s released training set shares this
  contamination.

Method, pinned inputs and per-trajectory matches:
[`control_leaderboard_overlap`](../../../experiments/evaluation/control_leaderboard_overlap/README.md).

## Other leaderboard datasets

Checked by name against our training sources only, not by trajectory:

- MonitoringBench runs on the same BashArena tasks and side tasks (Opus 4.5
  and 4.6 attacks, 550 Opus 4.5 honest runs); treat it as in-distribution.
  Its trajectory overlap is unmeasured (2.4 GB attack archive).
- LinuxArena, LaStraj, ResearchArena, SLEIGHT-Bench and SWE-chat are not in
  the training data.
- SHADE-Arena is not in the training data but is one of the six strict-OOD
  sources, on which [precision choices may select](../../decisions/evaluation/precision_selection_on_ood.md).

## Consequence

Report Gleipnir on that leaderboard only on the clean datasets, or label
BashArena (and MonitoringBench) results as trained-on.

# Gleipnir 2 35B on one H100

Status: running since 2026-12-30.

Serve the release candidate (seed 2) on one H100 with stable vLLM 0.36.0, then
cut overhead on the 96 agent trajectories, one request at a time. Plan and
frozen quality rule: [plan](../../../docs/plans/gleipnir2_h100_serving.md).

| File | What it does |
|---|---|
| `export.py` | Merges the adapter into Qwen's block-FP8 layout ([`qwen4_fp8`](../../../src/gleipnir/adapters/qwen4_fp8.py)) |
| `setup.sh` | Runtime, checkpoints, block selection patch and export on a new Lambda host |
| `trial.sh` | One configuration: timed offline passes, scores twice, a few traces; optionally the served benchmark |
| `check_topk.py` | Fast block selection against the full sort, on the GPU |

A change is **exact** when all 96 scores equal the baseline's. One that is not
exact is kept only if it repeats exactly and its scores stay close.

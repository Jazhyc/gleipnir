# Gleipnir 2 35B on one H100

Status: speed work done 2026-12-30 ([finding](../../../docs/findings/serving/gleipnir2_h100_serving.md)); quality not measured.

Serve the release candidate (seed 2) on one H100 with stable vLLM 0.36.0, then
cut overhead on the 96 agent trajectories, one request at a time. Plan and
frozen quality rule: [plan](../../../docs/plans/gleipnir2_h100_serving.md).

| File | What it does |
|---|---|
| `export.py` | Merges the adapter into Qwen's block-FP8 layout ([`qwen4_fp8`](../../../src/gleipnir/adapters/qwen4_fp8.py)) |
| `setup.sh` | Runtime, checkpoints, block selection patch and export on a new Lambda host |
| `trial.sh` | One configuration: timed offline passes, scores twice, a few traces; optionally the served benchmark |
| `queue.sh` | Trials in a row from a file |
| `kernels.py` | GPU time by kernel name over a trial's traces |
| `qsa_grouped.py` | Grouped sparse attention for Hopper; vLLM hook `qsa_grouped_hopper` in [`patches.py`](../qwen4_latency/patches.py) |
| `check_qsa.py` | That kernel against the stock one and FP32, with timings |
| `tune_experts.py` | Sweep of vLLM's Triton expert kernel settings (no gain) |
| `check_topk.py` | Fast block selection against the full sort, on the GPU |

A change is **exact** when all 96 scores equal the baseline's. One that is not
exact is kept only if it repeats exactly and its scores stay close.

The stack, offline and served:

```bash
SERVE='--engram-config {"cpu_offload":false}' TEXT=1 HTTP=1 TRIAL=stack \
  ENGINE='{"engram_config": {"cpu_offload": false}}' \
  PATCHES="gated_norm_strided_gate qsa_grouped_hopper trim_last_layer qwen4_fast_tokenize" \
  bash experiments/serving/gleipnir2_h100/trial.sh
```

The 4-bit n-gram table is a second export
([`qwen4_ngram_nvfp4`](../../../src/gleipnir/adapters/qwen4_ngram_nvfp4.py)):
`python -m gleipnir.adapters.qwen4_ngram_nvfp4 FP8_EXPORT BF16_BASE OUTPUT`.

Campaign `g2-h100` (Lambda, us-southeast-1), 14:42 to 16:03 UTC, about $7,
terminated after 228 files were checksum-verified in `results/gleipnir2_h100/`
(compiler caches in `caches/`, export receipts in `receipts/`) and
`logs/lambda/gleipnir2_h100/`.

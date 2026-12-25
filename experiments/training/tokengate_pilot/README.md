# TokenGate pilot

Learned token pruning for Gleipnir 2 35B. The hypothesis, stages, baselines,
selection rules and costs are in the [plan](../../../docs/plans/tokengate_pilot.md);
this file records what was built and run.

## Stage 0: code, CPU only (2026-12-25)

| Part | Where |
| --- | --- |
| Spans, per-segment selection (keep rate or threshold), scorer, attention gains, reference gated attention | `src/gleipnir/training/token_gate.py` |
| Gated Qwen 4 forward: shared prefix, full and pruned branches, stage split | `src/gleipnir/training/backends/qwen4_token_gate.py` |
| One update on one or two processes: packs, both losses, global gradient norm, AdamW groups, one saved adapter | `src/gleipnir/training/gated_pipeline.py` |

Both go-on criteria hold on the random 8-layer test model (sparse attention at
layers 3 and 7, gate at 3, split after layer 4), with per-segment reference
kernels:

- A zero gate that prunes nothing gives the ungated logits (FP32, tolerance
  1e-6 absolute, 1e-5 relative), at full context and at a keep rate of 1.
- Two Gloo processes give the single-process gradients (1e-7, 1e-4), then the
  same metrics, adapter and gate after two clipped AdamW steps: gated with one
  or two units in flight, ungated, and gated in BF16.

The tests also check that packed rows prune as they would alone, that finished
segments keep their blocks when a trajectory grows, that the pipeline's
gradients equal those of one joint graph (with and without checkpointing), and
that every gate parameter gets a gradient.

```bash
pytest tests/training/test_token_gate.py tests/training/test_qwen4_token_gate.py
pytest tests/integration/test_gated_pipeline.py
```

This says nothing about quality, speed or memory: the test model is random.

### Choices that differ from the paper

- **Score scale:** a fixed, bounded function (±8) instead of an RMS over the
  input, so later text cannot change earlier choices.
- **Score unit:** the mean over each 4-token block. Blocks that are only partly
  trajectory are protected.
- **Temperature:** `log m / log p`, with both counts capped at the indexer's
  2,048-token budget, since a sparse layer never reads more keys.
- **Minimum kept:** the 512-token floor applies to the first segment. A floor
  on the whole row would change earlier choices as the row grows.
- **Optimizer:** AdamW for the gate too; the paper uses Muon for its matrices.

## Stage 1: the H100 port

One ungated BF16 epoch on two Lambda H100s, split by layer, against the first
round's B300 arm `fast-lr5e-5` (seed 0). Contract, changes from that arm, gates
and stop conditions: [`config.json`](config.json), frozen before launch. No
gated screen, OOD run, repeated seed or FP4 belongs to this stage.

| File | Role |
| --- | --- |
| `data.py` | the arm's rows and order; refuses any pack that differs from its 4,143 recorded packs |
| `run.py` | `train`, `score` (ID set, in the training stack) and `smoke` (gated memory and time only) |
| `kernels.py` | Hopper attention and GDN kernels against FP32 references, with timings |
| `compare.py` | applies the frozen gates to the results |
| `setup_host.sh`, `env.sh` | host setup and environment |

The gated kernel (`src/gleipnir/kernels/gated_qsa.py`) is the TileLang kernel
with each logit started at the key bias instead of zero. A first version kept
that kernel unchanged and carried the bias in 32 extra head channels
(`gate_channels`); a head width of 288 breaks the kernel's tiling (two-wide
instead of four-wide atomics, addresses modulo 9) and took 2.5x the ungated
time. Only the last-layer trim, which reads a few positions, still uses it.

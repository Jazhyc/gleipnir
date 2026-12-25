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

### Left for stage 1

- Connect the update to the training data, learning-rate schedule and run
  records. The existing trainer is unchanged and still refuses two devices.
- A GPU kernel with the key bias and its gradient. The reference is quadratic
  and refuses packs over 4,096 tokens.
- The last-layer trim is refused with a gate. The stored-layer planner and the
  compiled or fused hyper-connections have not been tested with it.
- NCCL transfers, load balance and memory on two H100s.

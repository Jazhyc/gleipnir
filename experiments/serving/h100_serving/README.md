# Serving the released monitors on an H100

Question: how fast can the released Gleipnir 4B and 27B serve on one H100,
starting from stock vLLM BF16 and adding the parts of the optimized B200 stack
that run on Hopper? The [plan](../../../docs/plans/h100_serving_port.md) lists
what carries over and the selection rule for FP8.

User scope (2026-12-08): report the end-to-end speedup, not a per-change
breakdown. Changes that give bitwise-identical outputs need no separate speed
or quality run. Precision changes (FP8) are checked for quality on the frozen
ID and OOD sets.

**Compute.** Lambda `gpu_1x_h100_sxm5` in us-southeast-1 (`$4.89/h`), campaign
`h100-serving`, with the persistent filesystem `gleipnir-h100`
(`/lambda/nfs/gleipnir-h100`). The filesystem keeps the Hugging Face cache,
the release weights (`models/`) and every compiler and JIT cache (`cache/`).
`run.py` copies weights to local disk before serving, because memory-mapped
reads from Lambda's NFS stall.

**Benchmark.** The 96 agent trajectories
(`gleipnir.serving.agent_benchmark.agent_only`), timed at 8 concurrent and one
request at a time, three passes after warmup. `summary.json` gives median
prompt tokens/s and p50/p95 latency; `hardware.json` records the GPU, driver,
clocks, CPU and runtime versions; `backends` lists the attention and GDN
kernels vLLM chose.

```bash
python -m experiments.serving.h100_serving.run --model 4b --step stock --session base01
```

Results go to `results/h100_serving/<session>/<model>_<step>/`, server logs to
`logs/lambda/h100_serving/<session>/`.

## Run log

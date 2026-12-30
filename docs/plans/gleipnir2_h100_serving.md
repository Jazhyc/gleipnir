# Serving Gleipnir 2 35B on an H100 with stable vLLM

Status: speed, ID and OOD done on 2026-12-30 ([finding](../findings/serving/gleipnir2_h100_serving.md)); the version 2 image is in progress. Quality at long contexts is out of scope for now (user, 2026-12-30), so step 2's retrieval gate is dropped.
Date: 2026-12-30.

Goal (user, 2026-12-30): H100 support for Gleipnir 2 35B, on the stable vLLM
release in place of the pinned nightly. The candidate is unchanged: seed 2,
`nvfp4-lr5e-5-s2`. The release covers the native 1,048,576-token window; the
4M-token target and the 1% / 0.1% FPR thresholds are dropped.

## Desk check (vLLM 0.36.0 source, 2026-12-30; nothing run)

vLLM 0.36.0 (2026-12-25) is the first stable release with
`Qwen4MoeForConditionalGeneration`. It contains our pinned nightly commit
`926d5b192`, and brings torch 2.14.0, FlashInfer 0.7.6.post1 and CUDA 13.2
wheels.

| Piece | B300 stack | On an H100 (SM90) |
|---|---|---|
| Routed experts | NVFP4 | No FP4 tensor cores: block FP8, as in Qwen's official FP8 checkpoint. Record which backend `auto` picks. |
| Dense projections | NVFP4 | BF16 first, as in Qwen's FP8 checkpoint; FP8 is a later option |
| KV cache | NVFP4 | Accepted from SM80 up; SM80-90 use FlashInfer's default paged kernel |
| Indexer cache | FP8 | Triton kernel with reduced-precision accumulation on SM90 (about 1e-4 relative, by vLLM's comment) |
| N-gram table | GPU memory | Host memory (vLLM's default); the instance has 225 GiB |
| Block selection | stock top-k with split tie settling | FlashInfer `gvr_2` needs SM100, so another top-k runs. vllm#67044 is still open; `canonical_topk.py`'s audited file is unchanged in 0.36.0, so the patch applies. |
| Our compiled kernels (`libgleipnir_qwen4.so`, direct attention) | yes | SM100-family only; dropped |
| Our host-side patches (Gigatoken, gated norm, engine I/O) | yes | Some audited files are unchanged in 0.36.0; each needs its own check |

**Memory.** Qwen's FP8 checkpoint is 60 GB with the n-gram table, against
114 GB in BF16, whose table is about 40 GB. BF16 would leave almost nothing of
80 GB for the cache, so there is no BF16 control on this GPU: compare with the
saved BF16-merge predictions of the same rows.

## Steps

1. **FP8 export (CPU code, tests here).** Start from Qwen's FP8 checkpoint
   (`96ea0a85…`): replace the dense tensors the adapter changes with the merged
   BF16 ones, and requantize the merged experts in its 128x128 block format.
   Check: quantizing the unadapted BF16 experts reproduces Qwen's tensors, or
   the difference is explained.
2. **Bring-up.** One Lambda `gpu_1x_h100_sxm5` with driver 580. Merge, export,
   serve on stock 0.36.0 with only the block-selection patch. Record the
   backends that ran. Gates: 25 canary rows repeat within the
   [base screen's limits](../../experiments/evaluation/qwen4_ood/README.md)
   and at least 11 of 12 retrievals.
3. **Speed.** The 96 agent trajectories, one at a time, three passes, and
   single prompts up to 1M tokens.
4. **Quality.** ID (3,012 rows), then OOD once (6,395 rows), student prompt,
   one sequence at a time.
5. **Then decide with the user** whether host-side patches or FP8 projections
   are worth adding, and package the recipe.

**Quality rule, frozen before scoring.** The recipe keeps quality if ID macro
pAUROC@20 is at least 0.9107 (the BF16 merge's 0.9207 less 0.01). OOD runs only
if that holds. It is reported against the BF16 merge's 0.8994, with a drop over
0.01 called a quality cost, and selects nothing.

**Speed readings.** At $4.89/h, 98K prompt tokens/s matches the B300 stack's
$0.0138 per million and 31K matches Gleipnir 27B's $0.0437.

**Stop** if the model does not fit with a cache for one 1M-token prompt, a gate
fails without a known cause, or ID misses the rule.

**Compute.** Estimated 2 to 3 hours, about $10 to $15; H100 throughput is a
guess (half the B200's 87K tokens/s on stock FP8). `gpu_1x_h100_sxm5` was
available in three regions on 2026-12-30. Launch needs the user's go-ahead;
terminate after collection.

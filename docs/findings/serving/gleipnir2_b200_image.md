# Gleipnir 2 runs on a B200 at 147K tokens/s

Status: completed
Date: 2026-12-31

Image `2.0-rc7` with this branch's code on one Runpod B200 (CA-WPG-1, driver 595.112.13), serving the
checkpoint that [passed ID and OOD on the B300](gleipnir2_b300_quality.md): NVFP4 experts, the H100's
FP8 projections, a 4-bit n-gram table. It was rebuilt there and all 92 file hashes match.
[Rules](../../../experiments/serving/gleipnir2_h100/README.md#the-same-weights-on-a-b200-user-2026-12-31-frozen-before-its-runs)
were frozen first. Results: `results/gleipnir2_b200/`.

96 agent trajectories as text, one request at a time, two starts each:

| Sparse-attention kernels | Tokens/s | Median | P95 | Mean score change from the B300 |
|---|---:|---:|---:|---:|
| Off (the default until now) | 141.7K, 142.2K | 74, 72 ms | 178 ms | 0.0135 (max 0.122) |
| **On** | **147.2K, 148.1K** | 69, 68 ms | 170, 177 ms | 0.0003 (max 0.010) |
| *B300, on* | *155.3K* | *66 ms* | *164 ms* | – |

- **The two kernels tested only on the B300 are now the B200's default** (direct sparse attention, fused
  block selection). They meet all three conditions: exact repeats, 4% more speed, scores within 0.02.
- **Scores nearly equal the B300's:** 87 of 96 are identical and no decision at 0.5 changes. Repeats within
  and across starts are exact. ID and OOD were not run on a B200.
- **1.04M-token prompts** take 11.3 s (11.5 s without the kernels), with identical scores.
- **Ready in 78 s** from compiled kernels (83 s with the two on), 500 s with none for the B200.
- **20.4M tokens fit in the GPU cache**, against 34.3M on the B300.
- At $8.99/h, 147K tokens/s is $0.017 per million, the same as this checkpoint's $0.017 on that B300 at $9.29/h.
- Not run: the session replay.

## `2.0-rc8` from an empty model folder (same day)

The published image on another B200 of the same region, through a copy with the same layers that starts
SSH, with no checks skipped. Results: `results/gleipnir2_b200/rc8_check/`.

- **It downloads and verifies the public weights and is ready in 120 s**, 82 s in a second start.
- **All 96 scores equal the earlier run's**, in both starts, at 144.3K and 142.7K tokens/s (147.2K and
  148.1K before; same kernels, another host).
- The Python example of the weights' model card runs as written.
- **One kernel is rebuilt in each new container, about 10 s:** our sparse-attention kernel, because the
  captured copies name the folder the code had on the capture Pods. Copies built with the image's
  paths, for the B200 and the B300, are in `rc8_check/qtoken.tar`; unpacked, they are not rebuilt.
  Image `2.0` is `rc8` plus these copies; it has not run on a GPU itself.

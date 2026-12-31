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
  Image `2.0` is `rc8` plus these copies; its own run is below.

## Released `2.0`: length sweep and cached sessions (user, same day)

One Runpod B200 (CA-WPG-1) and the image from the registry (digest `56930409…`), to put every line of
the project page's figure on one GPU. Results: `results/gleipnir2_b200/release_2.0/`.

- **All 96 scores equal `rc8`'s**, at 149.1K tokens/s as text and 152.4K as token ids.
- **Gleipnir 1's length sweep** (same text, one request at a time, nothing cached; medians):

  | Tokens | 4B | 27B | Gleipnir 2 |
  |---:|---:|---:|---:|
  | 32,768 | 0.157 s | 0.668 s | 0.197 s |
  | 65,536 | 0.376 s | 1.52 s | 0.401 s |
  | 131,072 | 0.986 s | 3.80 s | 0.855 s |
  | 262,144 | 2.93 s | 10.7 s | 1.87 s |
  | 524,288 | 9.79 s | 34.7 s | 4.37 s |
  | 1,048,576 (Gleipnir 2: one less) | 36.3 s | 125.9 s | 11.6 s |

- **2,048 new tokens after a cached context** (`--prefix-caching`; 18 requests each, medians):

  | Cached | As token ids | As text |
  |---:|---:|---:|
  | 99K | 37 ms | 67 ms |
  | 199K | 45 ms | 102 ms |
  | 498K | 71 ms | 174 ms |
  | 999K | 105 ms | 245 ms |

  A few text requests took up to 6.8 s. In those replayed at 99K and 199K here, the slow
  ones are ones whose added text changed the last cached token (the test cuts text at an arbitrary token),
  so most of the prompt was recomputed.
- **The automatic host cache** took 321 GiB of a 351 GiB limit in 8 s; ready in 126 s, against 123 s
  for the first start, which also downloaded the weights.
- **SSH and other commands** (user): one 11.7 MB layer more, tested as `2.0-rc11` on the same Pod. SSH was
  up 22 s after the switch while the server loaded, all 96 scores are identical and a given
  command runs as is. This became `2.0` (digest `97b9f3ae…`); later that
  day `2.0` got one more layer with only a new help text (`69f5d8bb…`).

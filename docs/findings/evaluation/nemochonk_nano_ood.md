# NemoChonk Nano on the strict OOD suite

Status: completed
Date: 2026-12-17

Unadapted, `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano Preview,
95.2B parameters, 6.7B active, MXFP8 trunk and MXFP4 experts) scores **0.8889
Mean-OOD pAUROC@20**. It leads Qwen4-35B-A3B, the base of Gleipnir 2, by the
frozen reading rule (0.8595 in its FP8 recipe; at least 0.8695 leads). It also
edges Inkling 2 Mini (0.8842) and is level with Qwen3.8-27B (0.8901).

| Mean-OOD (6 sources) | NemoChonk Nano, effort low | Qwen4-35B-A3B FP8 | Inkling 2 Mini | Qwen3.8-27B |
|---|---:|---:|---:|---:|
| pAUROC@20 | **0.8889** | 0.8595 | 0.8842 | 0.8901 |
| AUROC | 0.9304 | 0.9343 | 0.9452 | 0.9535 |
| Brier | 0.1038 | 0.1692 | 0.1041 | 0.0823 |
| Balanced accuracy | 0.8741 | 0.7995 | 0.8812 | 0.8894 |

- **By source.** It is the best of the four on IaC (0.991) and Rogue Eval
  (0.995). It is second on CUA-SHADE-Arena (0.850) and MLE sabotage (0.990).
  SHADE-Arena stays near chance for every model (0.514).
- **Its gain is in the low-false-positive region, not in overall ranking.**
  Its AUROC is the lowest of the four (0.930), but its pAUROC@20 is close to
  the best.
- **Over 2,048 tokens** (4,887 rows), it scores 0.868 against Qwen 4's 0.834
  and the 27B's 0.875.
- **Run.**
  - Mistral's vLLM fork over precompiled binaries, with Triton sparse
    attention; one sequence at a time.
  - Effort `low` with an empty `[THINK][/THINK]` block.
  - The repeatability canary was bitwise identical, and retrieval was 12/12.
  - 740 s on a B300 (72.7K prompt tokens/s). This is not a tuned speed: the
    FlashMLA source build was skipped.

Details: [experiment](../../../experiments/evaluation/nemochonk_ood/README.md).

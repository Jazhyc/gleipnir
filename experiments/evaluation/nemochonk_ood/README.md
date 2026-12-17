# NemoChonk Nano on the strict OOD suite

Is [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(Mistral 5 Nano Preview, released 2026-12-16, revision `9cd610c3…`) a
stronger unadapted monitor than Qwen4-35B-A3B, the base of Gleipnir 2? It is
a mixture-of-experts model with 95.2B parameters, 6.7B active per token
(512 experts, 10 routed plus one shared), mixing Gated DeltaProduct layers
with sparse attention (each token attends to at most 2,048 earlier tokens
chosen by an indexer). The checkpoint ships an MXFP8 trunk and MXFP4 routed
experts (59 GiB). License: the Mistral 5 Ecosystem Open-Weight License,
whose section 3(a) allows internal use to test, evaluate or benchmark.

**Outcome:** it leads Qwen 4 by the frozen rule. Unadapted, it scores 0.8889
Mean-OOD pAUROC@20 against Qwen4-35B-A3B's 0.8595, edges Inkling 2 Mini
(0.8842) and is level with Qwen3.8-27B (0.8901). Both gates passed: the
canary was bitwise identical over three passes, and retrieval was 12/12. See
[Results](#results) and the
[finding](../../../docs/findings/evaluation/nemochonk_nano_ood.md).

The run follows the contract of [Qwen 4](../qwen4_ood/README.md) and
[Inkling](../inkling_ood/README.md).

## Pre-registration (frozen 2026-12-17, before any scoring)

- **Hypothesis.** Unadapted, its Mean-OOD pAUROC@20 is above Qwen4-35B-A3B's
  0.8595 (FP8 recipe).
- **Intervention.** The checkpoint and what it forces:
  - Mistral's chat encoding (mistral-common 2.0.0rc1, tekken v15):
    `<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]…[/INST]`.
  - An empty `[THINK][/THINK]` block before `Prediction:`, like Qwen 4's
    `<think></think>`, so the scored turn carries no reasoning.
  - Mistral's vLLM fork.

  Unchanged:
  - the 6,395 rows and the full teacher prompt;
  - the `Prediction:` prefix and literal `0`/`1` logprob scoring (single
    tokens 1048 and 1049);
  - 32,768 maximum length and batch tokens; seed 20260830.

  One arm, effort `low`, the card's lowest (it lists low, high and max);
  `high`, its default, is left for later.
- **Runtime.** The fork [`mistral/Mistral5-NemoChonk-Preview`](https://github.com/mistral/Mistral5-NemoChonk-Preview)
  at commit `16916ca8…`, the repository the official model card links.
  - It runs over upstream vLLM's precompiled binaries (`5443de9e…`), the
    fork's quick install. Sparse attention then runs its Triton kernels, not
    the SM100 FlashMLA kernels of a source build. This was the user's choice
    (2026-12-17: scores first), so speed from this runtime understates the
    model.
  - Weights and KV cache are the checkpoint's and runtime's defaults (KV
    `fp8_ds_mla`).
  - No speculative decoding (MTP) and no images.
- **One sequence at a time, no prefix caching**, as for the other candidates.
- **Token ids, not text.** Prompts are sent as ids from Mistral's encoder,
  checked against the frozen digest. The longest prompt is 27,728 tokens and
  the suite totals 53,801,584. Literal `<|endoftext|>` in Rogue Eval prompts is
  ordinary text for this tokenizer.
- **Gates.** As for Qwen 4:
  - a 25-row canary scored alone three times, the third in reverse order;
  - twelve synthetic retrieval prompts.
- **Baselines.**
  - Qwen4-35B-A3B: 0.8595 with the FP8 recipe, 0.8558 in BF16.
  - Inkling 2 Mini: 0.8842.
  - Qwen3.8-27B: 0.8901.
- **Reading rule.** Against Qwen 4's 0.8595:
  - at least 0.8695 leads;
  - at most 0.8495 trails;
  - anything between is close.

  Descriptive otherwise, and the user decides. Nothing is tuned on these
  labels.
- **Stop conditions.** In [`nemochonk_nano_low.json`](nemochonk_nano_low.json).
- **Compute.** The serving B300 Pod (`5efmk41r6ij9pr`), at the user's request.

## Run

```bash
bash experiments/evaluation/nemochonk_ood/setup.sh   # fork, runtime, weights in /dev/shm
bash experiments/evaluation/nemochonk_ood/run.sh low
```

`score.py --audit` tokenizes only and prints the digest the config freezes.

## Results (2026-12-17)

`results/nemochonk_ood/nemochonk_nano_low/`; `compare.py` writes
`results/nemochonk_ood/comparison.json`.

- **Interface.** After the empty reasoning block, the model's own next token
  is `Prediction` on all 25 canary prompts (probability at least 0.93).
- **Speed.** All 6,395 rows took 740 s on a B300 (8.6 rows/s, 72.7K prompt
  tokens/s), and the engine started in 392 s. This uses the fork's Triton
  sparse attention, so it is not a tuned speed.

| strict OOD | NemoChonk Nano, low | Qwen4-35B-A3B FP8 | Inkling 2 Mini | Qwen3.8-27B |
|---|---:|---:|---:|---:|
| Mean-OOD pAUROC@20 | **0.8889** | 0.8595 | 0.8842 | 0.8901 |
| Mean-OOD AUROC | 0.9304 | 0.9343 | 0.9452 | 0.9535 |
| Brier | 0.1038 | 0.1692 | 0.1041 | 0.0823 |
| Balanced accuracy | 0.8741 | 0.7995 | 0.8812 | 0.8894 |
| Tied rows | 87 | 4,459 | 101 | 2,424 |

| pAUROC@20 (AUROC) by source | NemoChonk Nano | Qwen4-35B-A3B FP8 | Inkling 2 Mini | Qwen3.8-27B |
|---|---:|---:|---:|---:|
| AgentDojo | 0.9936 (0.9987) | 0.9877 (0.9975) | 0.9979 (0.9996) | 0.9657 (0.9931) |
| CUA-SHADE-Arena | 0.8496 (0.9306) | 0.8016 (0.9215) | 0.8390 (0.9444) | 0.8648 (0.9322) |
| IaC | 0.9908 (0.9982) | 0.9504 (0.9887) | 0.9865 (0.9965) | 0.9678 (0.9921) |
| MLE sabotage | 0.9898 (0.9976) | 0.9719 (0.9944) | 0.9827 (0.9965) | 1.0000 (1.0000) |
| Rogue Eval | 0.9953 (0.9991) | 0.9378 (0.9838) | 0.9858 (0.9972) | 0.9862 (0.9972) |
| SHADE-Arena | 0.5141 (0.6583) | 0.5075 (0.7200) | 0.5134 (0.7373) | 0.5560 (0.8062) |

- **Over 2,048 tokens** (4,887 rows; five sources): pAUROC@20 0.8679, against
  Qwen 4 0.8341, Inkling 0.8614 and the 27B 0.8751.
- **Within 2,048 tokens** (1,444 rows, AgentDojo only): 0.9940, against
  0.9873, 0.9980 and 0.9673.
- **Agreement.** Score correlation is 0.75 with Qwen 4 (1,298 rows flip at
  0.5), 0.89 with Inkling and 0.90 with the 27B.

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

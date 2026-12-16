# Training-free token slack of Gleipnir 2 35B

Designed 2026-12-16 at the user's request, after reading TokenGate
([arXiv:2610.26754](https://arxiv.org/abs/2610.26754): a learned gate after an
early layer keeps the top-K prompt tokens and later layers process only
those, trained with a LoRA and the average of a full and a pruned loss).
Gleipnir 2 35B's decision token reads at most 2,048 tokens in each of its 10
sparse-attention layers, so most of a long trajectory reaches it only
indirectly. This diagnostic asks how much of that slack exists **without
training**.

- **What it can show.** A lower bound on the slack (quality kept with most
  trajectory tokens dropped means the slack is large), where the decision
  reads (how many blocks, how much the layers agree), and whether the model's
  own selection beats random tokens at the same budget.
- **What it cannot show** (user's caveat). A trained gate changes the
  features: the pruned-loss training acts like a regularizer that moves
  evidence into the kept tokens. The paper's trained gate beats the best
  training-free method (this kind) by up to 6.4×. A poor result here does not
  rule TokenGate out; a trained pilot is the real test.
- **Model.** The Gleipnir 2 35B candidate (`nvfp4-lr5e-5-s2`), merged BF16,
  pinned vLLM nightly with canonical block selection, BF16 KV cache, one
  request at a time, eager mode (the selection recorder runs in Python).
- **Recording** (`canonical_topk.record_last_row`, opt-in through
  `GLEIPNIR_QSA_RECORD`). For each full prompt, the blocks (4 tokens each)
  each layer selects for the decision token, with their indexer scores.
- **Arms** (`run.py`). Keep the instruction through the envelope opening, the
  envelope close through `Prediction:`, and the trajectory tokens of: every
  selected block (`union`), each layer's 128 or 32 best blocks (`top128`,
  `top32`), or the same number of uniformly drawn trajectory blocks per row
  (`random-*`, seed 20261216). Kept tokens are renumbered contiguously, as in
  GemFilter. ID: all arms; OOD: `union` and `top128` with their controls.
  Prompts are tokenized in three segments, so the `full` pass (not the
  official predictions) is the reference.
- **Reading** (frozen now, descriptive). Per arm: share of trajectory tokens
  kept, macro pAUROC@20 against `full`, mean absolute score shift, and the
  gap to the random control. Slack is "large" for an arm keeping at most 25%
  of trajectory tokens within 0.01 of `full` on ID and OOD; "selection
  matters" where the arm beats its random control by more than 0.01.

## Commands (new B300 Pod, 2026-12-17)

```bash
bash experiments/training/gleipnir2_first_round/setup_pod.sh   # both stacks, canonical selection
# copy results/gleipnir2_first_round/nvfp4-lr5e-5-s2/ (master, receipts) from the box first
/root/qwen4-train/bin/python -m experiments.training.gleipnir2_first_round.run merge nvfp4-lr5e-5-s2
GLEIPNIR_QSA_RECORD=/root/qsa_record.jsonl /root/qwen4-vllm/bin/python \
  -m experiments.serving.qwen4_token_slack.run --merged /root/merged/nvfp4-lr5e-5-s2 \
  --output results/qwen4_token_slack/s2
```

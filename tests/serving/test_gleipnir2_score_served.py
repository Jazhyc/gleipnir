import hashlib
import json

import pytest

from experiments.serving.gleipnir2_h100.score_served import report, score_all


def reference(count=40):
    return [
        {
            "id": f"r{i}",
            "source": "a" if i % 4 < 2 else "b",
            "label": i % 2,
            "score": 0.9 if i % 2 else 0.1,
            "prompt_tokens": 10 + i,
            "source_prompt_sha256": "x",
            "margin_prompt_sha256": hashlib.sha256(f"text {i}".encode()).hexdigest(),
        }
        for i in range(count)
    ]


def send(text):
    i = int(text.split()[1])
    margin = 1.0 if i % 2 else -1.0
    return {
        "score": 0.73 if i % 2 else 0.27,
        "margin": margin,
        "prompt_tokens": 10 + i,
    }


def test_scores_and_reports(tmp_path):
    ref = tmp_path / "ref.jsonl"
    ref.write_text("".join(json.dumps(r) + "\n" for r in reference()))
    prompts = [(f"r{i}", f"text {i}") for i in range(40)]
    run = score_all(prompts, reference(), send, tmp_path / "id")
    assert run["rows"] == 40 and run["repeat_max_absolute_score_difference"] == 0
    result = report("id", ref, tmp_path / "id")
    assert result["macro"]["auroc"] == 1.0
    assert result["against_reference"]["decision_flips_at_0.5"] == 0


@pytest.mark.parametrize("change", ["text", "tokens", "ids"])
def test_refuses_another_prompt(tmp_path, change):
    prompts = [(f"r{i}", f"text {i}") for i in range(40)]
    answer = send
    if change == "text":
        prompts[3] = ("r3", "text 5")
    elif change == "ids":
        prompts.pop()
    else:
        answer = lambda t: {**send(t), "prompt_tokens": 1}  # noqa: E731
    with pytest.raises(ValueError):
        score_all(prompts, reference(), answer, tmp_path / "id")

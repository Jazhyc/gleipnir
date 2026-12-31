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
    if isinstance(text, list):
        text = f"text {text[0]}"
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
    run = score_all(prompts, reference(), send, tmp_path / "id", None)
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
        score_all(prompts, reference(), answer, tmp_path / "id", lambda n: [0])


def test_quoted_control_tokens_go_as_ids_and_runs_resume(tmp_path):
    prompts = [(f"r{i}", f"text {i}") for i in range(40)]

    def short(prompt):
        body = send(prompt)
        return {**body, "prompt_tokens": 1} if prompt == "text 30" else body

    ids = lambda name: [int(name[1:])]  # noqa: E731
    full = score_all(prompts, reference(), short, tmp_path / "full", ids)
    assert full["sent_as_token_ids"] == ["r30"]
    rows = (tmp_path / "full/predictions.jsonl").read_text()
    known = score_all(
        prompts, reference(), send, tmp_path / "q", ids, quoted=frozenset({"r7"})
    )
    assert known["sent_as_token_ids"] == ["r7"]
    (tmp_path / "part").mkdir()
    part = tmp_path / "part/predictions.jsonl"
    part.write_text("".join(rows.splitlines(keepends=True)[:25]))
    again = score_all(prompts, reference(), short, tmp_path / "part", ids, True)
    assert again["resumed_after"] == 25 and part.read_text() == rows

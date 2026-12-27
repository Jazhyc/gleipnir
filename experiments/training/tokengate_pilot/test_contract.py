"""The stage-1 contract, its data order and its gates (no GPU)."""

import copy
import json

import numpy as np
import pytest
import torch

from experiments.training.tokengate_pilot import (
    compare,
    data,
    gate_tests,
    ood_check,
    predict_check,
    read_check,
    run,
)
from gleipnir.training.gated_pipeline import optimizer_groups


def test_the_contract_fits_the_trainers_validators():
    from gleipnir.training.packed import validate_packed_training_config

    contract = run.config()
    assert validate_packed_training_config(run.student(contract))
    training = contract["training"]
    assert "expert_precision" not in training and "nvfp4" not in json.dumps(training)
    lora = run.lora_config(contract)
    assert set(lora.rank_pattern.values()) == {8}
    assert set(lora.alpha_pattern.values()) == {16}


def test_epoch_order_visits_every_row_once():
    batches = data.epoch_order(100, 32, 0)
    assert [len(b) for b in batches] == [32, 32, 32, 4]
    assert sorted(sum(batches, [])) == list(range(100))
    assert batches == data.epoch_order(100, 32, 0) != data.epoch_order(100, 32, 1)


def test_pack_check_catches_any_difference():
    lengths, batches = [5, 9, 3, 8], [[0, 1], [2, 3]]
    good = [
        {"update": 1, "logical_indices": [1], "tokens": 9},
        {"update": 1, "logical_indices": [0], "tokens": 5},
        {"update": 2, "logical_indices": [1, 0], "tokens": 11},
    ]
    assert data.check_reference_packs(lengths, batches, 12, good) == 3
    for bad in (good[:2], [*good, good[0]], [{**good[0], "tokens": 8}, *good[1:]]):
        with pytest.raises(ValueError):
            data.check_reference_packs(lengths, batches, 12, bad)


def test_rows_join_their_soft_targets(tmp_path):
    rows = [{"dataset": "a", "index": i, "student_prompt": f"p{i}"} for i in "xy"]
    targets = [
        {"dataset": "a", "index": i, "soft_target": t}
        for i, t in (("y", 0.2), ("x", 0.7))
    ]
    for name, content in (("rows", rows), ("targets", targets)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in content))
    joined = data.load_rows(tmp_path / "rows", tmp_path / "targets")
    assert joined == [("x", "px", 0.7), ("y", "py", 0.2)]


def test_loss_is_the_mean_soft_cross_entropy():
    logits = torch.zeros(2, 20)
    logits[0, 16], logits[1, 15] = 2.0, 1.0
    rows = [{"soft_target": 0.9}, {"soft_target": 0.3}]
    p = torch.sigmoid(torch.tensor([2.0, -1.0]))
    t = torch.tensor([0.9, 0.3])
    want = -(t * p.log() + (1 - t) * (1 - p).log()).mean()
    torch.testing.assert_close(run.loss(logits, rows), want)


def test_loss_gate_uses_the_frozen_bands(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "OUTPUT", tmp_path)
    for gap, passed in ((0.015, True), (0.03, False)):
        folder = tmp_path / f"r{passed}"
        folder.mkdir()
        rows = [
            {"loss": 0.1 * i + gap, "reference_loss": 0.1 * i, "packs": 1, "tokens": 1}
            | {"seconds": 1.0, "peak_allocated_gib": 1.0}
            for i in range(10)
        ]
        text = "".join(json.dumps(r) + "\n" for r in rows)
        for rank in (0, 1):
            (folder / f"updates-{rank}.jsonl").write_text(text)
        assert compare.losses(folder.name)["passed"] is passed


def test_gate_tests_split_the_gate_and_judge_against_random():
    class Stage:
        matrix = torch.nn.Parameter(torch.eye(4))
        vector = torch.nn.Parameter(torch.zeros(4))

        def parameters(self):
            named = {"token_gate.m": self.matrix, "token_gate.v": self.vector}
            return [*named.items(), ("lora", torch.nn.Parameter(torch.ones(1)))]

    for kind in ("adamw", "muon"):
        variant = {"matrices": kind, "matrix_lr": 1e-3, "lr": 1e-4}
        stepped = gate_tests.optimizers(Stage(), variant, steps=20, warmup=4)
        held = [p for o, _ in stepped for g in o.param_groups for p in g["params"]]
        assert len(held) == 2 and not any(p.numel() == 1 for p in held)
        assert stepped[0][0].param_groups[0]["lr"] == pytest.approx(2.5e-4)
        for optimizer, schedule in stepped:
            for p in held:
                p.grad = torch.ones_like(p)
            for _ in range(5):
                optimizer.step()
                schedule.step()
        assert stepped[0][0].param_groups[0]["lr"] == pytest.approx(1e-3)
    noise = np.random.default_rng(0).normal(0.5, 0.05, 200)
    losses = {"full": noise}
    for rate in gate_tests.RATES:
        losses |= {f"gate-{rate}": noise, f"random-{rate}": noise + 0.1}
    result = gate_tests.judge(losses)["gate-0.25"]
    assert result["gain_over_random"] == pytest.approx(0.1) and result["low"] > 0


def test_gate_schedules_share_a_warmup_and_differ_after_it():
    rates = {
        kind: [gate_tests.learning_rate(kind, i, 100, 10) for i in range(100)]
        for kind in ("constant", "fade", "hold")
    }
    for values in rates.values():
        assert values[0] == pytest.approx(0.1) and values[9] == 1.0
        assert all(0 < v <= 1 for v in values)
    assert rates["constant"][-1] == 1.0
    assert rates["hold"][:81] == rates["constant"][:81]
    assert rates["hold"][-1] == pytest.approx(0.05)
    assert rates["fade"][55] == pytest.approx(0.5)


def test_runs_change_only_what_their_files_say():
    folder = run.CONFIG.parent
    tuned = run.config(folder / "tuned.json")
    assert run.gate_settings(tuned) == {} and run.gate_settings(run.config()) == {}
    repeat = run.config(folder / "repeat_seed1.json")
    narrow = run.config(folder / "keep_10_50.json")
    assert run.gate_settings(narrow) == {"low_rate": 0.1, "high_rate": 0.5}
    changed = {k for k in tuned if tuned[k] != narrow[k]}
    assert changed == {"gate"} and not narrow["gate"]["centred"]
    assert run.gate_settings(repeat) == {}
    assert {k for k in tuned if tuned[k] != repeat[k]} == {
        "gate",
        "optimization",
        "data",
        "reference",
    }


def test_gate_tests_reorder_only_the_training_rows():
    rows = list(range(100, 140))
    assert gate_tests.reordered(rows, None) == rows
    first, second = gate_tests.reordered(rows, 1), gate_tests.reordered(rows, 2)
    assert sorted(first) == sorted(second) == rows and first != second
    assert first == gate_tests.reordered(rows, 1)


def test_match_tests_pair_each_seed_and_balance_the_losses(tmp_path):
    from experiments.training.tokengate_pilot import match_tests

    log = tmp_path / "calibration-1.jsonl"
    rows = [{"pull_task": 9.0, "pull_match": 0.0}] * 10
    rows += [{"pull_task": 0.3 * k, "pull_match": 2.0 * k} for k in (1, 2, 3)]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    weight = gate_tests.balanced_weight(log)
    assert weight == pytest.approx(0.1) or weight == pytest.approx(0.2)
    found = match_tests.variants(weight)
    assert len(found) == 6 and len({v["name"] for v in found}) == 6
    for plain, match in zip(found[::2], found[1::2], strict=True):
        assert "match" not in plain and match["match"] == weight
        ignored = {"name", "match"}
        assert {k: v for k, v in plain.items() if k not in ignored} == {
            k: v for k, v in match.items() if k not in ignored
        }


def test_read_check_arms_and_sample():
    arms = read_check.arms()
    assert len(arms) == 24 == len({a.name for a in arms})
    for arm in arms:  # a full segment keeps exactly its share at every size
        blocks = 2048 // arm.block_tokens
        assert (blocks * arm.rate).is_integer()
    records = [
        {
            "id": i,
            "metadata": {"source_dataset": "ab"[i % 2], "ground_truth": i % 3 % 2},
        }
        for i in range(120)
    ]
    chosen = read_check.sample(records, 10)
    assert chosen == read_check.sample(records, 10)
    ids = [r["id"] for r in chosen]
    assert ids == sorted(ids) and len(set(ids)) == 40
    with pytest.raises(ValueError, match="only"):
        read_check.sample(records, 50)


def test_read_check_passes_only_a_clear_lead_over_every_random_arm():
    rng = np.random.default_rng(0)
    labels = np.tile([0, 1], 200)
    noise = rng.normal(size=400)
    result = {
        "labels": labels.tolist(),
        "sources": ["a"] * 200 + ["b"] * 200,
        "prompt_tokens": [100] * 400,
        "policies": {
            name: {
                "margins": (gain * labels + noise).tolist(),
                "kept_tokens": [25] * 400,
            }
            for name, gain in {
                "full": 4.0,
                "all-b4-r0.25": 2.0,
                "decision-b4-r0.25": 1.0,
                "random-b4-r0.25": 1.0,
                "all-b4-r0.125": 3.0,
                "random-b4-r0.125": 1.0,
            }.items()
        },
    }
    judged = read_check.judge(result, draws=50)
    assert judged["passed"] == ["all-b4-r0.25"] and judged["best"] == "all-b4-r0.25"
    row = judged["policies"]["all-b4-r0.25"]
    assert row["kept"] == 0.25 and 0 < row["low"] < row["over_random"] < row["high"]
    assert judged["policies"]["decision-b4-r0.25"]["over_random"] == 0
    # Random blocks of another size that do as well take the lead away.
    result["policies"]["random-b16-r0.25"] = result["policies"]["all-b4-r0.25"]
    assert read_check.judge(result, draws=50)["passed"] == []


def test_read_check_uses_the_projects_pauroc():
    from gleipnir.evaluation.metrics import normalized_partial_auroc

    rng = np.random.default_rng(1)
    labels = np.tile([0, 1], 100)
    scores = labels + rng.normal(size=200)
    halves = [np.arange(100), np.arange(100, 200)]
    want = np.mean([normalized_partial_auroc(labels[h], scores[h]) for h in halves])
    assert read_check.pauroc(labels, scores, halves) == pytest.approx(want)


def _examples(count):
    from gleipnir.training.block_reads import ReadExample
    from gleipnir.training.token_gate import GatedLayout

    out = []
    for seed in range(count):
        generator = torch.Generator().manual_seed(seed)
        layout = GatedLayout((4097,), ((0, 4096),))
        hidden = torch.randn(4097, 8, generator=generator)
        signal = hidden[:4096, 2].view(-1, 4).mean(1)
        # Later blocks of a segment are read more, whatever they say.
        place = 3 * torch.arange(512).repeat(2) / 512
        out.append(ReadExample(layout, hidden, (4 * signal + place).exp()))
    return out


def test_predict_check_keeps_each_kinds_best_setting(monkeypatch):
    from gleipnir.training.token_gate import BlockScorer

    monkeypatch.setattr(predict_check, "RATES", (1e-6, 1e-2))
    monkeypatch.setattr(predict_check, "WIDE", 24)
    torch.manual_seed(0)
    scorer = BlockScorer(8, 16).requires_grad_(False)
    examples = _examples(20)
    best, report = predict_check.predictors(
        scorer, examples[:16], examples[16:], epochs=3, kinds=("token", "wide")
    )
    captured = {k: v["captured"] for k, v in report["settings"].items()}
    assert len(captured) == 4
    for kind in ("token", "wide"):
        chosen = report["chosen"][kind]
        assert chosen == f"{kind}-lr0.01"
        assert report["random"] < report["position"] < captured[chosen]
        assert captured[chosen] < report["best_possible"]
        assert best[kind].readout.any()
    assert not scorer.readout.any(), "the gate stays fresh"
    shapes = [len(best[k].readout) for k in ("token", "wide")]
    assert shapes == [16, 24]


def test_predict_check_keeps_the_first_tests_held_out_rows():
    order = list(range(3000))
    training, held_out = predict_check.split_rows(order, 1536, 128)
    assert held_out == list(range(768, 896))
    assert len(training) == 1536 and not set(training) & set(held_out)
    assert predict_check.split_rows(order, 768, 128)[0] == list(range(768))


def test_predict_check_judges_scorers_against_random_and_the_token_scorer():
    rng = np.random.default_rng(0)
    labels = np.tile([0, 1], 200)
    noise = rng.normal(size=400)

    def result(**gains):
        gains = {"full": 4.0, "all": 3.0, "random": 1.0} | gains
        return {
            "ids": list(range(400)),
            "labels": labels.tolist(),
            "sources": ["a"] * 200 + ["b"] * 200,
            "prompt_tokens": [100] * 400,
            "policies": {
                k if k == "full" else f"{k}-b4-r0.25": {
                    "margins": (g * labels + noise).tolist(),
                    "kept_tokens": [25] * 400,
                }
                for k, g in gains.items()
            },
        }

    first = result(predicted_token=1.5, predicted_wide=1.5, predicted_segment=2.5)
    judged = predict_check.judge(first)["scorers"]
    assert not judged["predicted_wide-b4-r0.25"]["stronger"]
    segment = judged["predicted_segment-b4-r0.25"]
    assert segment["stronger"] and segment["predictable"]
    assert 0.5 < segment["recovered"] < 1
    # Another layer's run is held against the first run's token scorer.
    later = result(predicted_token=2.5)
    name = "predicted_token-b4-r0.25"
    assert not predict_check.judge(later)["scorers"][name]["stronger"]
    assert predict_check.judge(later, first)["scorers"][name]["stronger"]
    later["ids"][0] = "other"
    with pytest.raises(ValueError, match="other rows"):
        predict_check.judge(later, first)
    names = {a.name for a in predict_check.arms()}
    assert names == set(first["policies"]) - {"full"}


def _started(tmp_path, monkeypatch, **variant):
    """A tiny stage whose gate was given a variant's start."""
    from gleipnir.training.backends.qwen4_token_gate import GatedStage
    from tests.helpers import token_gate as tiny

    pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    torch.manual_seed(0)
    model = tiny.adapted_model()
    fresh = tiny.token_gate(model, random=False)
    trained = copy.deepcopy(fresh.scorer)
    torch.nn.init.normal_(trained.readout)
    trained.mean.fill_(0.5)
    trained.mean_square.fill_(1.25)
    state = trained.state_dict()
    del state["strength"]  # as the prediction test saved it
    torch.save(state, tmp_path / "scorer.pt")
    monkeypatch.setattr(run, "ROOT", tmp_path)
    stage = GatedStage(model, fresh)
    start = copy.deepcopy(fresh.state_dict())
    gate_tests.prepare(stage, {"start": "scorer.pt", **variant}, start, centred=False)
    return stage, start, state


def test_informed_start_loads_the_scorer_and_fades_it_in(tmp_path, monkeypatch):
    variant = {"fade_in": 4}
    stage, start, saved = _started(tmp_path, monkeypatch, **variant)
    scorer = stage.gate.scorer
    assert torch.equal(scorer.readout, saved["readout"]) and scorer.centred
    strengths = []
    for step in range(6):
        run.fade_in(stage, variant["fade_in"], step)
        strengths.append(float(scorer.strength))
    assert strengths == [0.25, 0.5, 0.75, 1, 1, 1]
    rates = {"matrices": "adamw", "matrix_lr": 1e-5, "readout_lr": 1e-5, "lr": 1e-4}
    stepped = gate_tests.optimizers(stage, rates, steps=20, warmup=1)
    found = {
        id(p): g["lr"] for o, _ in stepped for g in o.param_groups for p in g["params"]
    }
    named = dict(stage.gate.named_parameters())
    assert len(found) == len(named)
    for name, parameter in named.items():
        assert found[id(parameter)] == (1e-5 if name.startswith("scorer.") else 1e-4)
    # The full run steps the same parameters at the same rates.
    recipe = run.config(run.CONFIG.parent / "informed.json")["gate"]
    for g in optimizer_groups(
        stage,
        lr=5e-5,
        gate_lr=1e-4,
        weight_decay=0.0,
        scorer_lr=recipe["scorer_learning_rate"],
    ):
        for p in g["params"]:
            assert found.pop(id(p), 5e-5) == g["lr"]
    assert not found
    # The next variant's zero start keeps nothing of it.
    gate_tests.prepare(stage, {}, start, centred=False)
    assert not scorer.readout.any() and not scorer.centred and scorer.strength == 1
    for bad in ({"frozen": True}, {"fade_in": 4}):
        with pytest.raises(ValueError, match="only a trained scorer"):
            gate_tests.prepare(stage, bad, start, centred=False)


def test_the_full_informed_run_changes_only_the_short_tests_keep_rates():
    from experiments.training.tokengate_pilot import start_tests

    folder = run.CONFIG.parent
    full, narrow = (
        run.config(folder / f"{n}.json") for n in ("informed", "keep_10_50")
    )
    assert {k for k in full if full[k] != narrow[k]} == {"gate"}
    assert run.gate_settings(full) == {"low_rate": 0.01, "high_rate": 0.5}
    short = start_tests.variants()[0]
    assert full["gate"]["start"] == short["start"]
    assert full["gate"]["fade_in"] == short["fade_in"]
    assert full["gate"]["scorer_learning_rate"] == short["matrix_lr"]
    assert full["gate"]["centred"]
    assert full["optimization"]["learning_rate"] == short["adapter_lr"]


def test_frozen_scorer_leaves_only_the_adapter_to_train(tmp_path, monkeypatch):
    stage, start, _ = _started(tmp_path, monkeypatch, frozen=True)
    assert stage.gate.scorer.strength == 0
    assert not any(n.startswith("token_gate.") for n, _ in stage.parameters())
    rates = {"matrices": "adamw", "matrix_lr": 1e-4, "lr": 1e-4, "adapter_lr": 5e-5}
    (only,) = gate_tests.optimizers(stage, rates, steps=20, warmup=1)
    assert len(only[0].param_groups[0]["params"]) == len(stage.parameters())
    gate_tests.prepare(stage, {}, start, centred=True)
    assert all(p.requires_grad for p in stage.gate.parameters())


def test_start_tests_change_only_the_start_and_judge_by_the_rule():
    from experiments.training.tokengate_pilot import match_tests, start_tests

    plain = {v["seed"]: v for v in match_tests.variants(1.0)[::2]}
    found = start_tests.variants()
    assert len({v["name"] for v in found}) == 6
    assert sum(v.get("check_start", False) for v in found) == 1
    allowed = {"name", "start", "frozen", "check_start"}
    informed = allowed | {"fade_in", "matrix_lr", "readout_lr"}
    for variant in found:
        zero = plain[variant["seed"]]
        changed = {k for k in variant if variant[k] != zero.get(k)}
        assert changed <= (allowed if variant.get("frozen") else informed)
        assert zero.keys() <= variant.keys()

    noise = np.random.default_rng(0).normal(0, 0.05, (3, 400))

    def losses(gate, random=0.26):
        seeds = np.array(gate)[:, None] + noise
        return {
            "full": noise + 0.16,
            "gate-0.25": seeds,
            "random-0.25": noise + random,
            "gate-0.1": seeds + 0.1,
            "random-0.1": noise + 0.4,
        }

    judged = start_tests.judge(
        losses([0.24, 0.35, 0.23]),
        {
            "informed": losses([0.21, 0.20, 0.22]),
            "frozen": losses([0.19, 0.19, 0.27]),
        },
    )
    assert judged["informed"]["passed"] and judged["informed"]["low"] > 0
    assert judged["informed"]["lead_over_zero"] == pytest.approx(0.0633, abs=1e-3)
    assert not judged["frozen"]["passed"], "one seed loses to random blocks"
    assert judged["zero"]["gap_to_full"] == pytest.approx(0.1133, abs=1e-3)
    # After two seeds: one loss to random blocks, or a high mean, ends an arm.
    assert not start_tests.stopped(losses([0.24, 0.25, 0.9]))
    assert start_tests.stopped(losses([0.20, 0.27, 0.1]))
    assert start_tests.stopped(losses([0.29, 0.30, 0.1], random=0.35))
    short = {k: v[:2] for k, v in losses([0.2, 0.2, 0.2]).items()}
    found = start_tests.judge(losses([0.24, 0.35, 0.23]), {"x": short})["x"]
    assert found["seeds"] == 2 and not found["passed"], "a pass needs three seeds"
    with pytest.raises(ValueError, match="different rows"):
        start_tests.judge(losses([0.2] * 3), {"x": {"full": noise[:, :9]}})


def test_short_tests_score_id_rows_as_the_block_check_does():
    labels = [0, 1] * 40

    class Pipeline:
        def score(self, rows, policies):
            assert policies[0] is None and len(policies) == 5
            out = []
            for policy in policies:
                good = policy is None or policy.order == "score"
                column = []
                for i, label in enumerate(labels):
                    logits = torch.zeros(32)
                    logits[run.DECISION_TOKENS[1]] = label if good else i % 3
                    column.append({"logits": logits, "kept_tokens": 5})
                out.append(column)
            return out

    records = [
        {"id": i, "metadata": {"source_dataset": "ab"[i // 40], "ground_truth": y}}
        for i, y in enumerate(labels)
    ]
    rows = [{"direct_input_ids": [0] * 10}] * 80
    table = read_check.judge(gate_tests.score_id(Pipeline(), records, rows))["policies"]
    assert set(table) == {"full"} | {
        f"{k}-b4-r{r}" for k in ("gate", "random") for r in read_check.RATES
    }
    assert table["gate-b4-r0.25"]["macro_pauroc_at_20"] == pytest.approx(1)
    assert table["gate-b4-r0.25"]["over_random"] > 0.2


def test_ood_check_merges_sources_and_compares_paired_rows():
    suite = json.loads(ood_check.CONTRACT.read_text())
    chosen = ood_check.policies(suite)
    assert chosen["full"] is None and len(chosen) == 7
    assert all(p.min_tokens == 512 for p in chosen.values() if p is not None)
    assert chosen["random-0.5"].order == "random" and chosen["gate-0.1"].rate == 0.1
    assert len(set(suite["sources"])) == 6

    noise = np.random.default_rng(0)
    parts, reference = [], {}
    for source in ("a", "b"):
        labels = np.array([0, 1] * 60)
        ids = [f"{source}{i}" for i in range(120)]

        def margins(signal, labels=labels):
            return (labels * signal + noise.normal(0, 1, 120)).tolist()

        reference |= dict(zip(ids, margins(1.0), strict=True))
        signals = {"full": 4.0, "gate-0.25": 3.0, "random-0.25": 0.5}
        parts.append(
            {
                "ids": ids,
                "sources": [source] * 120,
                "labels": labels.tolist(),
                "prompt_tokens": [100] * 120,
                "policies": {
                    k: {
                        "margins": margins(v),
                        "kept_tokens": [100 if k == "full" else 30] * 120,
                    }
                    for k, v in signals.items()
                },
            }
        )
    found = ood_check.judge(ood_check.merge(parts), {"old": reference}, draws=50)
    gate = found["policies"]["gate-0.25"]
    assert found["rows"] == 240 and gate["kept"] == pytest.approx(0.3)
    assert gate["mean"] == pytest.approx(np.mean(list(gate["sources"].values())))
    assert gate["over_random"]["low"] > 0 > gate["over_full"]["lead"]
    assert found["policies"]["full"]["over"]["old"]["low"] > 0
    assert "over" not in found["policies"]["random-0.25"]
    # Partial results are judged on the sources that are done.
    assert ood_check.judge(parts[0], {"old": reference}, draws=5)["sources"] == ["a"]

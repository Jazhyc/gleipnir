"""The arms differ from the bring-up job only in data, schedule, recipe, seed
and rate, and the selection rule reads the summaries as frozen."""

import pytest

from experiments.training.gleipnir2_first_round import compare, jobs

DATA_AND_SCHEDULE = {
    "job_name",
    "data_scope",
    "deception_rows",
    "student_rows",
    "student_rows_sha256",
    "soft_targets",
    "soft_targets_sha256",
    "train_rows",
    "selection_manifest",
    "selection_sha256",
    "num_train_epochs",
    "max_steps",
    "save_steps",
    "completion_loss_weight",
    "learning_rate",
    "seed",
    "adaptive_microbatching",
    "output_dir",
    "causal_adapter_dir",
    "model_dir",
    "hydra_log_dir",
}


@pytest.fixture
def base():
    if not jobs.BRINGUP_JOBS.exists():
        pytest.skip("needs results/qwen4_training_bringup/jobs.jsonl")
    return jobs.bringup_job()


def changed(job, base):
    return {k for k in set(job) | set(base) if job.get(k) != base.get(k)}


def test_bringup_arm_changes_only_data_and_schedule(base):
    job = jobs.job("bringup-lr5e-5")
    assert changed(job, base) <= DATA_AND_SCHEDULE
    assert job["qsa_attention_backend"] == "tilelang_qsa"
    assert job["gated_delta_backend"] == "fla"
    assert "residual_stream_dtype" not in job


def test_fast_arms_add_only_the_speed_recipe(base):
    for arm in ("fast-lr5e-5", "fast-lr2e-5", "fast-lr1e-4"):
        job = jobs.job(arm)
        assert changed(job, base) <= DATA_AND_SCHEDULE | set(jobs.FAST)
        assert {k: job[k] for k in jobs.FAST} == jobs.FAST
    assert jobs.job("fast-lr2e-5")["learning_rate"] == 2e-5
    assert jobs.job("fast-lr1e-4")["learning_rate"] == 1e-4


def test_nvfp4_arm_adds_only_expert_precision(base):
    job = jobs.job("nvfp4-lr5e-5")
    assert changed(job, base) <= DATA_AND_SCHEDULE | set(jobs.FAST) | {
        "expert_precision"
    }
    assert job["expert_precision"] == "nvfp4"
    control = jobs.job("fast-lr5e-5")
    assert changed(job, control) <= {
        "expert_precision",
        "job_name",
        "output_dir",
        "causal_adapter_dir",
        "model_dir",
    }


def test_arms_share_rows_targets_seed_and_ranks(base):
    specs = jobs.config()["arms"]
    trained = [a for a, spec in specs.items() if spec["recipe"] != "average"]
    arms = [jobs.job(arm) for arm in trained]
    for arm, job in zip(trained, arms, strict=True):
        assert job["seed"] == specs[arm]["seed"]
        assert job["seed"] == 0 or arm.startswith("nvfp4-lr5e-5-s")
    for key in (
        "student_rows",
        "soft_targets",
        "rank",
        "lora_alpha",
        "lora_expert_rank",
        "lora_target_modules",
        "lora_target_parameters",
    ):
        assert len({str(a[key]) for a in arms}) == 1, key
    assert arms[0]["train_rows"] == 7836 and arms[0]["num_train_epochs"] == 1.0


def _summary(macro, stride, gloom):
    groups = [
        {"group": "test_stride", "pauroc_at_20": stride},
        {"group": "gloom_exfiltration", "pauroc_at_20": gloom},
    ]
    return compare.metrics(
        {
            "metrics": {
                "macro": {
                    "macro": {"pauroc_at_20": macro, "auroc": 0.9, "brier": 0.1},
                    "groups": groups,
                    "diagnostics": {"tied_rows": 0},
                }
            }
        }
    )


def test_selection_rule():
    control = _summary(0.90, 0.95, 0.85)
    assert compare.stage_1(control, _summary(0.915, 0.95, 0.88))["passed"]
    assert not compare.stage_1(control, _summary(0.93, 0.95, 0.91))["passed"]
    verdicts = compare.stage_2(
        control,
        {
            "fast-lr2e-5": _summary(0.93, 0.95, 0.91),
            "fast-lr1e-4": _summary(0.91, 0.94, 0.88),
        },
    )["arms"]
    assert verdicts["fast-lr2e-5"]["verdict"] == "replaces 5e-5"
    assert verdicts["fast-lr1e-4"]["verdict"].startswith("close call")
    guarded = compare.stage_2(control, {"x": _summary(0.93, 0.93, 0.93)})["arms"]["x"]
    assert guarded["verdict"].startswith("close call")
    assert (
        compare.stage_2(control, {"x": _summary(0.87, 0.9, 0.84)})["arms"]["x"][
            "verdict"
        ]
        == "ruled out"
    )


def test_nvfp4_rule():
    control = _summary(0.91, 0.95, 0.87)

    def verdict(macro, stride, gloom):
        return compare.stage_3(control, _summary(macro, stride, gloom))["verdict"]

    assert verdict(0.905, 0.945, 0.865) == "keeps quality"
    assert verdict(0.92, 0.97, 0.87) == "keeps quality"
    assert verdict(0.885, 0.93, 0.84) == "loses quality"
    assert verdict(0.895, 0.94, 0.85).startswith("close call")
    # Within the macro margin but one source more than 0.02 behind.
    assert verdict(0.905, 0.98, 0.84).startswith("close call")


def test_seed_arms_differ_from_seed_0_only_in_seed():
    control = jobs.job("nvfp4-lr5e-5")
    names = {"seed", "job_name", "output_dir", "causal_adapter_dir", "model_dir"}
    for seed in (1, 2):
        job = jobs.job(f"nvfp4-lr5e-5-s{seed}")
        assert changed(job, control) <= names and job["seed"] == seed
    spec = jobs.config()["arms"]["nvfp4-avg012"]
    assert spec["sources"] == ["nvfp4-lr5e-5", "nvfp4-lr5e-5-s1", "nvfp4-lr5e-5-s2"]
    with pytest.raises(ValueError):
        jobs.job("nvfp4-avg012")


def test_seed_average_rule():
    seeds = {
        "nvfp4-lr5e-5": _summary(0.91, 0.95, 0.87),
        "nvfp4-lr5e-5-s1": _summary(0.90, 0.95, 0.85),
        "nvfp4-lr5e-5-s2": _summary(0.92, 0.96, 0.88),
    }
    above = compare.stage_4(seeds, _summary(0.91, 0.95, 0.87))
    assert above["release_candidate"] == "nvfp4-avg012"  # ties favour the average
    below = compare.stage_4(seeds, _summary(0.905, 0.95, 0.86))
    assert below["release_candidate"] == "nvfp4-lr5e-5-s2"
    assert abs(below["seed_spread"] - 0.02) < 1e-12


def test_splits_share_one_engine_only_when_settings_match():
    import json

    from experiments.training.gleipnir2_first_round import score

    contract = json.loads((score.HERE / "config.json").read_text())
    id_engine = score.split_engine(contract, "id")
    ood_engine = score.split_engine(contract, "ood")
    assert id_engine["max_model_len"] == ood_engine["max_model_len"]
    assert ood_engine["set"] != id_engine["set"]
    with pytest.raises(ValueError):
        score.split_engine(contract, "test")

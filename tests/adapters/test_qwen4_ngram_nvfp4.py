"""The NVFP4 n-gram table export, on a tiny checkpoint."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from gleipnir.adapters import qwen4_ngram_nvfp4 as ngram

PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


def test_codes_round_to_nearest_even():
    x = torch.tensor([0.0, 0.25, 0.26, 0.75, -1.0, 2.5, 3.5, 5.0, -6.0])
    assert ngram._codes(x).tolist() == [0, 0, 1, 2, 10, 4, 6, 6, 15]


def test_round_trip_and_nibble_order():
    torch.manual_seed(0)
    rows = torch.randn(64, 32) * torch.logspace(-2, 0, 64)[:, None]
    table_scale = float(rows.abs().max()) / (6 * 448)
    packed, scale = ngram.quantize_rows(rows, table_scale)
    assert packed.shape == (64, 16) and scale.shape == (64, 2)
    got = ngram.dequantize_rows(packed, scale, table_scale)
    assert ((got - rows).norm() / rows.norm()) < 0.12
    # vLLM reads the even element from the low nibble.
    low = ngram._values(packed & 0xF) * scale.float().repeat_interleave(8, 1)
    assert torch.allclose(low * table_scale, got[:, 0::2])
    zero, _ = ngram.quantize_rows(torch.zeros(2, 32), 1.0)
    assert not (zero & 0x77).any()


@pytest.mark.parametrize("fp8", [True, False])
def test_export_replaces_only_the_table(tmp_path, fp8):
    torch.manual_seed(1)
    table = [torch.randn(10, 32).to(torch.bfloat16) for _ in range(2)]
    other = torch.randn(4, 4)
    base, source, out = (tmp_path / n for n in ("base", "source", "out"))
    base.mkdir(), source.mkdir()
    keys = [f"{PREFIX}.shard_{i}.weight" for i in range(2)]
    save_file(dict(zip(keys, table, strict=True)), str(base / "a.safetensors"))
    (base / ngram.INDEX).write_text(
        json.dumps({"weight_map": dict.fromkeys(keys, "a.safetensors")})
    )
    first = dict(zip(keys, table, strict=True))  # an NVFP4 export keeps it BF16
    if fp8:
        first = {k: t.to(torch.float8_e4m3fn) for k, t in first.items()}
        first[f"{PREFIX}.weight_scale"] = torch.ones(1)
    save_file(first | {"kept": other}, str(source / "x.safetensors"))
    save_file({"lm_head.weight": other}, str(source / "y.safetensors"))
    weight_map = dict.fromkeys([*first, "kept"], "x.safetensors")
    weight_map["lm_head.weight"] = "y.safetensors"
    (source / ngram.INDEX).write_text(json.dumps({"weight_map": weight_map}))
    (source / "config.json").write_text(json.dumps({"text_config": {"a": 1}}))
    receipt = ngram.export(source, base, out, "cpu")
    got = load_file(str(out / "x.safetensors"))
    assert torch.equal(got["kept"], other)
    assert f"{PREFIX}.weight_scale" not in got
    scale = got[f"{PREFIX}.weight_scale_2"].item()
    for key, rows in zip(keys, table, strict=True):
        restored = ngram.dequantize_rows(got[key], got[key + "_scale"], scale)
        assert (restored - rows.float()).norm() / rows.float().norm() < 0.12
    assert 0 < receipt["relative_error"] < 0.12
    index = json.loads((out / ngram.INDEX).read_text())["weight_map"]
    assert index.keys() == got.keys() | {"lm_head.weight"}
    config = json.loads((out / "config.json").read_text())
    assert config["text_config"] == {"a": 1, "ple_embedding_dtype": "nvfp4"}
    assert (out / "y.safetensors").stat().st_ino == (
        source / "y.safetensors"
    ).stat().st_ino
    with pytest.raises(FileExistsError):
        ngram.export(source, base, out, "cpu")

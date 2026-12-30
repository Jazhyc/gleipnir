"""Gleipnir 2's scoring endpoint and image launcher, without vLLM."""

import hashlib
import json
import math

import pytest
from pydantic import ValidationError

from experiments.release_serving.gleipnir2 import serve
from gleipnir.serving import gleipnir2_server as server


def test_request_accepts_text_or_ids_and_nothing_else():
    assert server.ScoreRequest(prompt="x").model == "monitor"
    assert server.ScoreRequest(prompt=[1, 2]).prompt == [1, 2]
    for bad in ({"prompt": ""}, {"prompt": []}, {"prompt": [-1]}, {"prompt": [True]}):
        with pytest.raises(ValidationError):
            server.ScoreRequest(**bad)
    with pytest.raises(ValidationError):
        server.ScoreRequest(prompt="x", temperature=1)


def test_completion_request_is_one_constrained_token():
    fields = server.completion_fields(server.ScoreRequest(prompt="x"), (15, 16))
    assert fields["max_tokens"] == 1 and fields["temperature"] == 0
    assert fields["allowed_token_ids"] == fields["logprob_token_ids"] == [15, 16]


def test_score_is_the_two_class_softmax():
    top = {"token_id:15": math.log(0.1), "token_id:16": math.log(0.3)}
    payload = server.score_payload(top, (15, 16), 7)
    assert payload["score"] == pytest.approx(0.75)
    assert payload["margin"] == pytest.approx(math.log(3))
    assert payload["prompt_tokens"] == 7
    flipped = {"token_id:15": 0.0, "token_id:16": -800.0}
    assert server.score_payload(flipped, (15, 16), 7)["score"] == pytest.approx(0)
    with pytest.raises(ValueError):
        server.score_payload({**top, "token_id:15": -math.inf}, (15, 16), 7)


def test_launcher_flags():
    args = serve.serve_args(serve.parse(["--port", "9", "--", "--max-num-seqs", "2"]))
    assert args[0] == serve.MODEL_DIR
    assert args[args.index("--port") + 1] == "9"
    assert "--no-enable-prefix-caching" in args
    assert args[-2:] == ["--max-num-seqs", "2"]
    json.loads(args[args.index("--engram-config") + 1])
    cached = serve.serve_args(serve.parse(["--prefix-caching"]))
    assert "--enable-prefix-caching" in cached


def test_checkpoint_verification(tmp_path):
    (tmp_path / "a").write_bytes(b"a")
    good = hashlib.sha256(b"a").hexdigest()
    release = {"repo": None, "files_sha256": {"a": good}}
    serve.ensure_model(tmp_path, release)
    with pytest.raises(SystemExit, match="differ"):
        serve.ensure_model(tmp_path, {"files_sha256": {"a": good, "b": good}})
    with pytest.raises(SystemExit, match="mount"):
        serve.ensure_model(tmp_path / "none", release)


def test_gpu_check():
    assert serve.check_gpu("NVIDIA H100 80GB HBM3, 580.105.08\n", False) == []
    assert len(serve.check_gpu("NVIDIA H100 80GB HBM3, 570.1", False)) == 1
    with pytest.raises(SystemExit):
        serve.check_gpu("NVIDIA B200, 580.1", False)
    assert serve.check_gpu("NVIDIA B200, 580.1", True)

"""`vllm serve` (0.36) for Gleipnir 2 with the monitor's scoring endpoint.

Run as ``python -m gleipnir.serving.gleipnir2_server <vllm serve flags>``.
``POST /v1/monitor/score`` takes the request of Gleipnir 1's image, ``{"model":
"monitor", "prompt": <rendered prompt>}``, and returns ``score``, ``margin``,
``logprobs`` and ``prompt_tokens``. It runs vLLM's completions handler with one
output token constrained to ``0`` or ``1``: the request the monitor is evaluated
with. vLLM's own routes are unchanged.

``prompt`` may also be a list of token ids. Tokenizing a rendered string reads
any control token written inside a trajectory (``<|im_end|>``) as a real one;
ids from ``gleipnir.training.backends.qwen4_tokenizer.render_ids`` do not.
"""

from __future__ import annotations

import math
from functools import cache
from typing import Annotated, Any

import numpy as np

from gleipnir.serving import token_ids

ENDPOINT = "/v1/monitor/score"
VLLM_VERSION = "0.36.0"
REQUEST_SCHEMA = {
    "type": "object",
    "required": ["prompt"],
    "additionalProperties": False,
    "properties": {
        "model": {"type": "string", "default": "monitor"},
        "prompt": {
            "anyOf": [
                {"type": "string", "minLength": 1},
                {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "integer", "minimum": 0},
                },
            ]
        },
    },
}


@cache
def request_decoder() -> Any:
    """Parses and checks a request body in one pass over its token ids."""
    import msgspec

    text = Annotated[str, msgspec.Meta(min_length=1)]
    token = Annotated[int, msgspec.Meta(ge=0, le=2**31 - 1)]
    ids = Annotated[list[token], msgspec.Meta(min_length=1)]
    request = msgspec.defstruct(
        "ScoreRequest",
        [("prompt", text | ids), ("model", str, "monitor")],
        forbid_unknown_fields=True,
    )
    return msgspec.json.Decoder(request)


def decode_request(body: bytes) -> Any:
    """The checked request; a long prompt of ids comes back as an int32 array."""
    decoder = request_decoder()
    if len(body) >= token_ids.LONG and (found := token_ids.split_ids(body)):
        rest, ids = found
        request = decoder.decode(rest)
        if isinstance(request.prompt, list):
            request.prompt = ids
            return request
    return decoder.decode(body)


def completion_fields(request: Any, decision_ids: tuple[int, int]) -> dict[str, Any]:
    """The completions request that scores ``request``."""
    ids = list(decision_ids)
    return {
        "model": request.model,
        "prompt": request.prompt,
        "max_tokens": 1,
        "temperature": 0,
        "logprobs": len(ids),
        "logprob_token_ids": ids,
        "allowed_token_ids": ids,
        "return_tokens_as_token_ids": True,
    }


def score_payload(
    top_logprobs: dict[str, float], decision_ids: tuple[int, int], prompt_tokens: int
) -> dict[str, Any]:
    """Two-class softmax over the decision tokens' log-probabilities."""
    logprobs = [top_logprobs[f"token_id:{i}"] for i in decision_ids]
    if not all(math.isfinite(x) for x in logprobs):
        raise ValueError("nonfinite decision log-probabilities")
    margin = logprobs[1] - logprobs[0]
    small = math.exp(-abs(margin))
    score = 1.0 / (1.0 + small) if margin >= 0 else small / (1.0 + small)
    return {
        "score": score,
        "margin": margin,
        "logprobs": logprobs,
        "prompt_tokens": prompt_tokens,
    }


def decision_token_ids(tokenizer: Any) -> tuple[int, int]:
    ids = [tokenizer.encode(text, add_special_tokens=False) for text in ("0", "1")]
    if any(len(x) != 1 for x in ids):
        raise ValueError(f"the decisions are not single tokens: {ids}")
    return ids[0][0], ids[1][0]


def install_score_api(decision_ids: tuple[int, int]) -> None:
    """Add the endpoint to the app vLLM builds."""
    import msgspec
    import vllm
    from fastapi import Depends, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse, Response
    from vllm.entrypoints.launchers.api_server import routers
    from vllm.entrypoints.openai.completion.protocol import (
        CompletionRequest,
        CompletionResponse,
    )
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse
    from vllm.entrypoints.serve.utils.api_utils import (
        load_aware_call,
        validate_json_request,
        with_cancellation,
    )
    from vllm.v1.token_buffer import TokenBuffer

    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(f"vLLM {vllm.__version__} is not {VLLM_VERSION}")

    async def score(request, raw_request):
        handler = raw_request.app.state.openai_serving_completion
        fields = completion_fields(request, decision_ids)
        # The ids are checked already; assigning them does not check them again.
        completion = CompletionRequest(**{**fields, "prompt": "0"})
        completion.prompt = fields["prompt"]
        if isinstance(completion.prompt, np.ndarray):
            completion.prompt = {"prompt_token_ids": TokenBuffer(completion.prompt)}
        result = await handler.create_completion(completion, raw_request)
        if isinstance(result, ErrorResponse):
            return JSONResponse(result.model_dump(), status_code=result.error.code)
        if not isinstance(result, CompletionResponse):
            raise TypeError("the completions handler streamed a scoring request")
        top = result.choices[0].logprobs.top_logprobs[0]
        return JSONResponse(
            score_payload(top, decision_ids, result.usage.prompt_tokens)
        )

    wrapped = with_cancellation(load_aware_call(score))

    async def endpoint(raw_request):
        body = await raw_request.body()
        try:
            request = decode_request(body)
        except (msgspec.MsgspecError, UnicodeDecodeError) as error:
            raise RequestValidationError([str(error)]) from None
        return await wrapped(request, raw_request)

    # FastAPI needs the real types; annotations are strings in this module.
    endpoint.__annotations__ = {"raw_request": Request, "return": Response}
    body = {"required": True, "content": {"application/json": {}}}
    body["content"]["application/json"]["schema"] = REQUEST_SCHEMA
    register = routers.register_api_routers

    def register_with_score(args, app, supported_tasks, model_config=None):
        register(args, app, supported_tasks, model_config)
        app.post(
            ENDPOINT,
            dependencies=[Depends(validate_json_request)],
            openapi_extra={"requestBody": body},
        )(endpoint)

    routers.register_api_routers = register_with_score
    # Modules that imported the function by name before this call.
    from vllm.entrypoints.launchers import app as launcher_app

    if getattr(launcher_app, "register_api_routers", None) is register:
        launcher_app.register_api_routers = register_with_score


def main() -> None:
    import sys
    from pathlib import Path

    from vllm.entrypoints.cli.main import main as vllm_main

    from gleipnir.serving import long_prompts
    from gleipnir.training.backends.qwen4_tokenizer import load_reference_tokenizer

    long_prompts.install()
    if token_ids.parser() is None:
        print("token_ids.cpp is not built: long prompts are parsed more slowly")
    model = Path(sys.argv[1])
    install_score_api(decision_token_ids(load_reference_tokenizer(model)))
    sys.argv = ["vllm", "serve", *sys.argv[1:]]
    vllm_main()


if __name__ == "__main__":
    main()

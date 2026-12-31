# Serving image 2: Gleipnir 2 35B on an H100, H200, B200 or B300, stable vLLM
# 0.36.0. Build with build.sh, which puts beside this file:
#   repository.tar        git archive of the commit (src/ and experiments/)
#   requirements.txt      the measured runtime's `uv pip freeze` (committed here)
#   qwen4-tokenizer.json  Gigatoken's tokenizer (gigatoken_json.py)
#   native.tar            the Blackwell kernels built by qwen4_latency/csrc/
#   caches.tar            compile and kernel caches captured on each GPU from an
#                         image built without them (their files name the GPU)
FROM nvidia/cuda:13.0.0-base-ubuntu24.04 AS base
ENV DEBIAN_FRONTEND=noninteractive
# The CUDA packages compile FlashInfer's and Triton's kernels at first use; their
# static libraries (except nvcc's default cudart) are unused.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-dev python3.12-venv gcc g++ libnuma1 ca-certificates tini openssh-server curl \
        cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0 cuda-nvrtc-dev-13-0 \
        libcublas-dev-13-0 libcusparse-dev-13-0 libcusolver-dev-13-0 \
        cuda-profiler-api-13-0 \
    && find /usr/local/cuda-13.0 \( -name '*_static*.a' -o -name '*.alt.*' \) ! -name libcudart_static.a -delete \
    && rm -rf /var/lib/apt/lists/* && rm -f /etc/ssh/ssh_host_* && mkdir -p /run/sshd

FROM base AS runtime
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv
COPY requirements.txt /tmp/requirements.txt
# FlashInfer's own index ships prebuilt kernels: keep those of the H100/H200 (sm90a),
# B200 (sm100a) and B300 (sm103a). Of the prebuilt cubins, SM107's are unused.
RUN uv venv -q --python /usr/bin/python3.12 /opt/gleipnir/venv \
    && export VIRTUAL_ENV=/opt/gleipnir/venv UV_COMPILE_BYTECODE=1 \
    && grep -vE '^flashinfer-(jit-cache|cubin)' /tmp/requirements.txt > /tmp/pypi.txt \
    && grep -E '^flashinfer-jit-cache(-sm(90|100|103)a)?==' /tmp/requirements.txt > /tmp/jit.txt \
    && uv pip install -q --no-cache --no-deps --torch-backend=cu132 -r /tmp/pypi.txt \
    && uv pip install -q --no-cache --no-deps --index-url https://flashinfer.ai/whl/cu130 -r /tmp/jit.txt \
    && uv pip install -q --no-cache --no-deps --index-url https://flashinfer.ai/whl "$(grep '^flashinfer-cubin==' /tmp/requirements.txt)" \
    && find $VIRTUAL_ENV/lib/python3.12/site-packages/flashinfer_cubin -type f -iregex '.*sm_?107[^/]*\.cubin' -delete
ADD repository.tar /opt/gleipnir/repo/
ADD native.tar /opt/gleipnir/repo/experiments/serving/qwen4_latency/csrc/
ENV PYTHONPATH=/opt/gleipnir/repo/src:/opt/gleipnir/repo
# A patched vLLM for each GPU family (vllm_trees.py); each patch checks the stock
# file's SHA-256 and fails the build if it differs.
RUN cd /opt/gleipnir/repo && P=/opt/gleipnir/venv/bin/python \
    && $P -m gleipnir.serving.token_ids \
    && $P -m compileall -q /opt/gleipnir/repo /opt/gleipnir/venv/lib/python3.12/site-packages/vllm \
    && $P -m experiments.release_serving.gleipnir2.vllm_trees /opt/gleipnir/vllm \
    && $P -m compileall -q /opt/gleipnir/vllm \
    && for s in hopper blackwell; do \
        PYTHONPATH=/opt/gleipnir/vllm/$s:$PYTHONPATH $P -c "import vllm; assert vllm.__file__.startswith('/opt/gleipnir/vllm/$s/')" || exit 1; \
    done

FROM base
COPY --from=runtime /opt/gleipnir /opt/gleipnir
COPY qwen4-tokenizer.json /opt/gleipnir/qwen4-tokenizer.json
ADD caches.tar /
ENV PATH=/opt/gleipnir/venv/bin:/usr/local/cuda-13.0/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONPATH=/opt/gleipnir/repo/src:/opt/gleipnir/repo \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda-13.0 \
    LIBRARY_PATH=/usr/local/cuda-13.0/lib64/stubs \
    GLEIPNIR_GIGATOKEN_JSON=/opt/gleipnir/qwen4-tokenizer.json \
    VLLM_CACHE_ROOT=/opt/gleipnir/cache/vllm \
    TORCHINDUCTOR_CACHE_DIR=/opt/gleipnir/cache/inductor \
    TRITON_CACHE_DIR=/opt/gleipnir/cache/triton \
    FLASHINFER_WORKSPACE_BASE=/opt/gleipnir/cache/flashinfer \
    DJ_JIT_CACHE_DIR=/opt/gleipnir/cache/deep_gemm
WORKDIR /opt/gleipnir/repo
EXPOSE 8000
# Host keys are made at start (start.sh), so no two containers share one.
COPY entrypoint.sh start.sh /
ENTRYPOINT ["/usr/bin/tini", "--", "/entrypoint.sh"]

# Serving image 1.3 (plan item 6): 1.2's runtime trees, pruned, on NVIDIA's
# CUDA 13 base instead of Runpod's PyTorch image, with this commit's code.
#   git archive -o repository.tar HEAD   (copied into this directory)
#   caches.tar from capture_caches.sh on each GPU the release serves (an empty
#   `tar -cf caches.tar -T /dev/null` builds without them)
#   docker build --build-arg SOURCE=ghcr.io/jazhyc/gleipnir-serve:1.2 -t gleipnir-serve:1.3-rc2 .
ARG SOURCE=ghcr.io/jazhyc/gleipnir-serve:1.2
FROM ${SOURCE} AS source

# The runtime without the distributions in prune.txt (deleted here, so the
# final COPY never carries them).
FROM source AS runtime
COPY prune.py prune.txt /tmp/prune/
RUN /tmp/gleipnir-vllm031-runtime/bin/python /tmp/prune/prune.py /tmp/prune/prune.txt

# The checkout at this commit (repository.tar from `git archive HEAD`) over
# 1.2's receipts and caches. The bound src/gleipnir/__init__.py stays, since
# the B200 stack's receipts pin its bytes.
FROM source AS repository
COPY repository.tar /tmp/repository.tar
RUN cd /workspace/gleipnir \
    && cp src/gleipnir/__init__.py /tmp/bound_init.py \
    && find . -mindepth 1 -maxdepth 1 ! -name .cache ! -name results -exec rm -rf {} + \
    && tar -xf /tmp/repository.tar \
    && cp /tmp/bound_init.py src/gleipnir/__init__.py \
    && install -m 755 experiments/release_serving/image/entrypoint.sh /opt/gleipnir-release/entrypoint.sh

FROM nvidia/cuda:13.0.0-base-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive
# Python 3.12.3 is the runtime venv's interpreter (pyvenv.cfg home /usr/local/bin); its
# headers and gcc build the C helper Triton compiles at startup.
# The CUDA 13 compiler packages are what the H100 stack's JIT builds use on a bare host;
# FlashInfer's B200 modules (FP4 quantization, sampling) also include the cuRAND and NVTX
# headers, without which ninja rebuilds them at startup and fails (b200cache01_failed_headers).
# JIT builds link dynamically, so the packages' static libraries (except nvcc's default cudart) are
# dropped, about 1.6 GB.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-dev libnuma1 openssh-server ca-certificates tini \
        cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0 cuda-nvrtc-dev-13-0 \
        libcublas-dev-13-0 libcusparse-dev-13-0 libcusolver-dev-13-0 \
        libcurand-dev-13-0 cuda-nvtx-13-0 \
    && ln -s /usr/bin/python3.12 /usr/local/bin/python3.12 \
    && ln -s /usr/bin/python3.12 /usr/local/bin/python3 \
    && find /usr/local/cuda-13.0 \( -name '*_static*.a' -o -name '*.alt.*' \) ! -name libcudart_static.a -delete \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd && chmod 1777 /tmp
COPY --from=runtime /tmp/gleipnir-vllm031-runtime /tmp/gleipnir-vllm031-runtime
COPY --from=source /tmp/gleipnir-serving-runtime /tmp/gleipnir-serving-runtime
COPY --from=source /tmp/gleipnir-gigatoken-0.10.0 /tmp/gleipnir-gigatoken-0.10.0
COPY --from=source /tmp/torchinductor_root /tmp/torchinductor_root
COPY --from=source /root/.cache /root/.cache
COPY --from=repository /opt/gleipnir-release /opt/gleipnir-release
COPY --from=repository /workspace/gleipnir /workspace/gleipnir
COPY start.sh /start.sh
# Compile/kernel caches and the bytecode serving imports compile, captured on
# each GPU (last, so a recapture rebuilds only this layer). FlashInfer's B200
# modules are rebuilt against this base on the B200 and captured with them.
# capture_caches.sh writes file entries only; rc5 and rc6's tar also held
# directory entries that left / at 700 and /tmp at 775 (apt-get then fails).
ADD caches.tar /
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    PYTHONUNBUFFERED=True \
    HF_HOME=/workspace/.cache/huggingface/ \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_XET_HIGH_PERFORMANCE=1 \
    TZ=Etc/UTC
WORKDIR /workspace/gleipnir
EXPOSE 8000
# tini reaps the server's children, so stopping a container that holds a large
# host tier does not leave a zombie that Docker cannot kill.
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/gleipnir-release/entrypoint.sh"]
CMD ["4b"]

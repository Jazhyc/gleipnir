#!/usr/bin/env bash
# Pod setup: Mistral's vLLM fork for NemoChonk at a pinned commit, installed
# over upstream vLLM's precompiled binaries (the fork's quick route; sparse
# attention then runs its Triton kernels, not the SM100 FlashMLA ones of a
# source build; user choice 2026-12-17), in its own environment; the pinned
# checkpoint in /dev/shm, fetched alongside.
set -euo pipefail
cd /workspace/gleipnir
L=logs/runpod/nemochonk_ood; mkdir -p $L
RT=/root/nemochonk-vllm SRC=/root/nemochonk-src
REPO=https://github.com/mistral/Mistral5-NemoChonk-Preview.git
COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
MODEL=mistralai/NemoChonk-Nano-95B-A7B-Preview REV=9cd610c3f4de49ebdaed5ca745acee74757713d6
command -v uv >/dev/null || pip install -q uv
export HF_HOME=/dev/shm/hf-nemochonk HF_HUB_DISABLE_TELEMETRY=1 HF_XET_HIGH_PERFORMANCE=1
[ -x /root/hf-dl/bin/python ] || { uv venv -q --python 3.12 /root/hf-dl; uv pip install -q --python /root/hf-dl/bin/python huggingface_hub hf_xet; }
/root/hf-dl/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL', revision='$REV', max_workers=16))" \
  > $L/download.log 2>&1 &
DL=$!
command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq git > /dev/null; }
[ -d $SRC/.git ] || git clone -q $REPO $SRC
git -C $SRC checkout -q $COMMIT
[ "$(git -C $SRC rev-parse HEAD)" = $COMMIT ] || { echo "fork commit mismatch"; exit 1; }
uv venv -q --clear --python 3.12 $RT
export PATH=/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0
# The fork's build requirements (torch 2.14.0), then the fork over the
# precompiled binaries of its upstream base commit (as its README pins).
# huggingface_hub: the build imports `kernels`, which needs it, undeclared.
uv pip install -q --python $RT/bin/python -r $SRC/requirements/build/cuda.txt huggingface_hub > $L/install.log 2>&1
cd $SRC
VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 \
  uv pip install --python $RT/bin/python -e . --no-build-isolation >> /workspace/gleipnir/$L/install.log 2>&1
cd /workspace/gleipnir
# The fork imports the Run:ai streamer even on one GPU (its [runai] extra).
uv pip install -q --python $RT/bin/python pandas scikit-learn httpx "runai-model-streamer[s3,gcs,azure]>=0.17.1" >> $L/install.log 2>&1
uv pip freeze --python $RT/bin/python > $L/runtime_freeze.txt
$RT/bin/python -c "import vllm, torch, mistral_common; print('runtime', vllm.__version__, torch.__version__, torch.version.cuda, mistral_common.__version__)"
echo "runtime installed $(date -Is)"
wait $DL || { echo "download FAILED"; tail -5 $L/download.log; exit 1; }
echo "download done $(date -Is)"; du -sh $HF_HOME
echo SETUP_DONE

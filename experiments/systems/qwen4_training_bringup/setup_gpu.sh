#!/usr/bin/env bash
# B200 Pod setup for the Qwen 4 training bring-up: its own environment (the
# CPU pins plus CUDA torch and the pinned training kernels), FlashQLA in its
# isolated target, and the BF16 checkpoint on the container disk, fetched in
# parallel with the builds.
set -euo pipefail
cd /workspace/gleipnir
L=logs/runpod/qwen4_training_bringup
RT=/root/qwen4-train
MODEL=Qwen/Qwen4-35B-A3B REV=c93e56b88723044caa5fb44d752795e41f7a0cc8
mkdir -p $L
# The serving image has neither pip nor uv: install the pinned uv release,
# checksum-verified.
if ! command -v uv >/dev/null; then
  command -v curl >/dev/null || { apt-get update -qq && apt-get install -y -qq curl; } >/dev/null
  U=https://github.com/astral-sh/uv/releases/download/0.13.5/uv-x86_64-unknown-linux-gnu.tar.gz
  curl -fsSL -o /root/uv.tar.gz $U && curl -fsSL -o /root/uv.tar.gz.sha256 $U.sha256
  (cd /root && sed 's#[^ ]*$#uv.tar.gz#' uv.tar.gz.sha256 | sha256sum -c -)
  tar -xzf /root/uv.tar.gz -C /usr/local/bin --strip-components=1
fi
export HF_HOME=/root/hf-qwen4 HF_HUB_DISABLE_TELEMETRY=1 HF_XET_HIGH_PERFORMANCE=1
uv venv -q --python 3.12 /root/hf-dl
uv pip install -q --python /root/hf-dl/bin/python huggingface_hub hf_xet
/root/hf-dl/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL', revision='$REV', max_workers=16))" \
  > $L/download.log 2>&1 &
DL=$!

# The serving image has the CUDA 13.0 compiler and dev headers, off PATH.
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$PATH
nvcc --version | tail -2 > $L/nvcc.txt
uv venv -q --python 3.12 $RT
uv pip install -q --python $RT/bin/python --index-url https://download.pytorch.org/whl/cu130 \
  "torch==2.14.1+cu130" > $L/install.log 2>&1
grep -v '^torch==' experiments/systems/qwen4_training_bringup/requirements-cpu.txt > /root/requirements-gpu.txt
# FLA 0.5.2 and the TileLang dependencies at their uv.lock versions.
uv pip install -q --python $RT/bin/python --index-url https://pypi.org/simple \
  -r /root/requirements-gpu.txt "torch==2.14.1+cu130" \
  --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
  flash-linear-attention==0.5.2 fla-core==0.5.2 \
  z3-solver==4.15.4.0 cloudpickle==3.1.2 ml-dtypes==0.5.4 psutil==7.2.2 \
  torch-c-dlpack-ext==0.1.5 tqdm==4.70.0 ninja==1.13.2 packaging setuptools wheel >> $L/install.log 2>&1
echo "python packages installed $(date -Is)"
# Dao causal-conv1d, built from source for SM100 (about 13 minutes cold).
CAUSAL_CONV1D_FORCE_BUILD=TRUE TORCH_CUDA_ARCH_LIST=10.0 MAX_JOBS=$(nproc) PATH=$RT/bin:$PATH \
  uv pip install --python $RT/bin/python --no-deps --no-build-isolation \
  causal-conv1d==1.6.2.post1 > $L/causal_conv1d_build.log 2>&1
echo "causal-conv1d built $(date -Is)"
uv pip install -q --python $RT/bin/python --no-deps -e . >> $L/install.log 2>&1

# FlashQLA in its isolated target, as experiments/fp4_stability/bootstrap_flashqla.sh.
revision=da06429d54b0f577de0a638f451ac8f0b395e0ac
target=.cache/kernels/flashqla-da06429
mkdir -p .cache/kernels/sources "$target"
$RT/bin/python - <<'PY'
import hashlib, json, tarfile, urllib.request
from pathlib import Path
revision = 'da06429d54b0f577de0a638f451ac8f0b395e0ac'
archive = Path('.cache/kernels/sources/flashqla-' + revision + '.tar.gz')
url = 'https://codeload.github.com/QwenLM/FlashQLA/tar.gz/' + revision
if not archive.exists():
    urllib.request.urlretrieve(url, archive)
with tarfile.open(archive) as source:
    source.extractall('.cache/kernels/sources', filter='data')
Path('.cache/kernels/flashqla-da06429/install_manifest.json').write_text(
    json.dumps(dict(revision=revision, source_url=url,
                    archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                    tilelang='0.1.12', tvm_ffi='0.1.11'), indent=2) + '\n')
PY
uv pip install -q --python $RT/bin/python --no-deps --target "$target" \
  tilelang==0.1.12 apache-tvm-ffi==0.1.11 >> $L/install.log 2>&1
QLA_VERSION_SUFFIX=+da06429 uv pip install -q --python $RT/bin/python --no-deps \
  --no-build-isolation --target "$target" ".cache/kernels/sources/FlashQLA-$revision" >> $L/install.log 2>&1
$RT/bin/python - <<'PY'
import hashlib, json
from pathlib import Path
target = Path('.cache/kernels/flashqla-da06429')
path = target / 'install_manifest.json'
manifest = json.loads(path.read_text())
manifest['package_sha256'] = {
    str(p.relative_to(target)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted((target / 'flash_qla').rglob('*'))
    if p.is_file() and p.suffix in {'.py', '.csv'}
}
path.write_text(json.dumps(manifest, indent=2) + '\n')
PY
echo "FlashQLA installed $(date -Is)"
uv pip freeze --python $RT/bin/python > $L/runtime_freeze.txt
$RT/bin/python -c "import torch, transformers, peft, fla, causal_conv1d; print('runtime', torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__, fla.__version__, causal_conv1d.__version__, torch.cuda.get_device_name())"
wait $DL || { echo "download FAILED"; tail -5 $L/download.log; exit 1; }
echo "download done $(date -Is)"; du -sh /root/hf-qwen4
echo SETUP_DONE

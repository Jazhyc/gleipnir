#!/usr/bin/env bash
# Pod setup: the pinned vLLM nightly in its own environment and one pinned
# checkpoint on the container disk, fetched side by side. Usage: setup.sh [bf16|fp8]
set -euo pipefail
cd /workspace/gleipnir
case ${1:-bf16} in
  bf16) L=logs/runpod/qwen4_ood MODEL=Qwen/Qwen4-35B-A3B REV=c93e56b88723044caa5fb44d752795e41f7a0cc8 ;;
  fp8) L=logs/runpod/qwen4_ood_fp8 MODEL=Qwen/Qwen4-35B-A3B-FP8 REV=96ea0a8503cae69ab63ba4710bce595e50d2998e ;;
  *) echo "unknown arm $1"; exit 2 ;;
esac
mkdir -p $L
RT=/root/qwen4-vllm
COMMIT=926d5b192cb02c7aa6d46535c6791408bf7fca71
command -v uv >/dev/null || pip install -q uv
export HF_HOME=/root/hf-qwen4 HF_HUB_DISABLE_TELEMETRY=1 HF_XET_HIGH_PERFORMANCE=1
uv venv -q --python 3.12 /root/hf-dl
uv pip install -q --python /root/hf-dl/bin/python huggingface_hub hf_xet
/root/hf-dl/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL', revision='$REV', max_workers=16))" \
  > $L/download.log 2>&1 &
DL=$!
uv venv -q --python 3.12 $RT
# The per-commit index pins the build even after the nightly index moves on.
uv pip install -q --python $RT/bin/python "vllm==0.35.0rc1.dev879+g926d5b192" --prerelease=allow \
  --extra-index-url https://wheels.vllm.ai/$COMMIT --index-strategy unsafe-best-match > $L/install.log 2>&1
uv pip install -q --python $RT/bin/python pandas scikit-learn httpx >> $L/install.log 2>&1
# FA4 at the training lock's pin, for the serving latency trials' QSA path; it
# adds only itself (CuTe DSL and FlashInfer unchanged).
uv pip install -q --python $RT/bin/python "flash-attn-4[cu13]==4.0.0b43" >> $L/install.log 2>&1
# Gigatoken for prompt tokenization in the latency stack (the
# qwen4_fast_tokenize patch with GLEIPNIR_GIGATOKEN_JSON); without its extras
# (awkward, typer), which its Tokenizer does not import.
uv pip install -q --python $RT/bin/python --no-deps "gigatoken==0.11.0" >> $L/install.log 2>&1
uv pip freeze --python $RT/bin/python > $L/runtime_freeze.txt
echo "runtime installed $(date -Is)"
$RT/bin/python -c "import vllm, torch, transformers; print('runtime', vllm.__version__, torch.__version__, transformers.__version__, torch.version.cuda)"
# Prebuilt kernels shorten the first start; a failure only means compiling them.
PATH=$RT/bin:$PATH timeout 600 flashinfer download-kernels > $L/kernels.log 2>&1 || echo "kernel download unavailable"
wait $DL || { echo "download FAILED"; tail -5 $L/download.log; exit 1; }
echo "download done $(date -Is)"; du -sh /root/hf-qwen4
# The Qwen 4 tokenizer.json Gigatoken reads, built from Qwen 3.5's and checked
# against Qwen 4's tiktoken encoding (experiments/serving/qwen4_latency).
G=/root/cache/qwen4_vllm/gigatoken; mkdir -p $G
Q35=$(/root/hf-dl/bin/python -c "from huggingface_hub import hf_hub_download as h; print(h('Qwen/Qwen3.5-4B', 'tokenizer.json', revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'))")
SNAP=$(/root/hf-dl/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL', revision='$REV', local_files_only=True))")
PYTHONPATH=src:. $RT/bin/python -m experiments.serving.qwen4_latency.gigatoken_json \
  --qwen35 "$Q35" --model "$SNAP" --output $G/qwen4-tokenizer.json > $L/gigatoken.log 2>&1 \
  || { echo "gigatoken tokenizer.json FAILED"; tail -5 $L/gigatoken.log; exit 1; }
echo SETUP_DONE

#!/usr/bin/env bash
# The latest vLLM nightly against the pinned build on the same GPU, FP8 recipe
# (official FP8 checkpoint, NVFP4 KV cache, FP8 indexer cache), stock kernels.
#   nightly.sh setup  install the newest nightly beside the pin, fetch the checkpoint
#   nightly.sh run    per runtime: 96-trajectory benchmark, long prompts, profile
#                     with two passes of scores, a profile of one 1M-token prompt,
#                     then long-context retrieval (long_retrieval.py) on the nightly
# TAG names the outputs (results/qwen4_ood/$TAG/{pin,nightly}). LONG=0 skips the
# long-prompt benchmark and the 1M profile, RETRIEVAL=0 the retrieval check.
set -euo pipefail
cd /workspace/gleipnir
TAG=${TAG:-nightly_20261216} LONG=${LONG:-1} RETRIEVAL=${RETRIEVAL:-1}
L=logs/runpod/qwen4_ood_$TAG R=results/qwen4_ood/$TAG E=experiments/evaluation/qwen4_ood M=experiments.evaluation.qwen4_ood
PIN=/root/qwen4-vllm NIGHTLY=/root/qwen4-vllm-nightly
mkdir -p $L
export HF_HOME=/root/hf-qwen4 PYTHONUNBUFFERED=1
export PYTHONPATH=/workspace/gleipnir/src:/workspace/gleipnir

case ${1:-} in
setup)
  export HF_HUB_DISABLE_TELEMETRY=1 HF_XET_HIGH_PERFORMANCE=1
  command -v uv >/dev/null || pip install -q uv
  [ -x /root/hf-dl/bin/python ] || { uv venv -q --python 3.12 /root/hf-dl;
    uv pip install -q --python /root/hf-dl/bin/python huggingface_hub hf_xet; }
  /root/hf-dl/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen4-35B-A3B-FP8', revision='96ea0a8503cae69ab63ba4710bce595e50d2998e', max_workers=16))" \
    > $L/download.log 2>&1 &
  DL=$!
  [ ! -e $NIGHTLY ] || { echo "$NIGHTLY exists"; exit 1; }
  uv venv -q --python 3.12 $NIGHTLY
  uv pip install -q --python $NIGHTLY/bin/python vllm --prerelease=allow \
    --extra-index-url https://wheels.vllm.ai/nightly --index-strategy unsafe-best-match > $L/install.log 2>&1
  uv pip install -q --python $NIGHTLY/bin/python pandas scikit-learn httpx >> $L/install.log 2>&1
  uv pip freeze --python $NIGHTLY/bin/python > $L/nightly_freeze.txt
  uv pip freeze --python $PIN/bin/python > $L/pin_freeze.txt
  for rt in $PIN $NIGHTLY; do
    $rt/bin/python -c "import vllm, torch, flashinfer; print('runtime', vllm.__version__, torch.__version__, torch.version.cuda, 'flashinfer', flashinfer.__version__)"
  done | tee $L/runtimes.txt
  PATH=$NIGHTLY/bin:$PATH timeout 600 flashinfer download-kernels > $L/kernels.log 2>&1 || echo "kernel download unavailable"
  wait $DL || { echo "download FAILED"; tail -5 $L/download.log; exit 1; }
  echo "SETUP_DONE $(date -Is)"
  ;;
run)
  # The 96 trajectories are not in the image: rsync data/b200_inference_benchmark first.
  [ -f data/b200_inference_benchmark/full.json ] || { echo "missing data/b200_inference_benchmark"; exit 1; }
  { nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader; lscpu | grep 'Model name'; } > $L/host.txt
  # The pin carries canonical block selection for scoring; measure it stock,
  # as on 2026-12-12, and restore the patch afterwards.
  PYTHONPATH=src:. $PIN/bin/python -m experiments.evaluation.qwen4_ood.canonical_topk --revert
  trap 'PYTHONPATH=src:. $PIN/bin/python -m experiments.evaluation.qwen4_ood.canonical_topk' EXIT
  for name in pin nightly; do
    [ $name = pin ] && RT=$PIN || RT=$NIGHTLY
    C=/root/cache/qwen4_ood_$name  # separate compile caches per build
    export PATH=$RT/bin:/usr/local/cuda/bin:/usr/bin:/bin CUDA_HOME=/usr/local/cuda
    export VLLM_CACHE_ROOT=$C/vllm TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton
    export FLASHINFER_WORKSPACE_BASE=$C/flashinfer VLLM_WORKER_MULTIPROC_METHOD=spawn
    export VLLM_ENGINE_READY_TIMEOUT_S=3600 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
    mkdir -p $R/$name
    $RT/bin/python -m $M.agent_bench --output $R/$name/agent_bench --model Qwen/Qwen4-35B-A3B-FP8 --cache nvfp4 > $L/$name-agent_bench.log 2>&1
    echo "$name agent_bench done $(date -Is)"
    if [ $LONG = 1 ]; then
      $RT/bin/python -m $M.agent_bench --output $R/$name/long_bench --model Qwen/Qwen4-35B-A3B-FP8 --cache nvfp4 --long > $L/$name-long_bench.log 2>&1
      echo "$name long_bench done $(date -Is)"
    fi
    $RT/bin/python -m $M.profile_prefill run --scores --config $E/qwen4_35b_a3b_fp8.json --output $R/$name/profile > $L/$name-profile.log 2>&1
    $RT/bin/python -m $M.profile_prefill summarize --output $R/$name/profile > $L/$name-profile_summary.txt 2>&1
    echo "$name profile done $(date -Is)"
    if [ $LONG = 1 ]; then
      # One 1,048,000-token prompt: how the indexer's logits and top-k split
      # the time that grows with context.
      $RT/bin/python -m $M.profile_prefill run --long 1048000 --config $E/qwen4_35b_a3b_fp8.json --output $R/$name/profile_1m > $L/$name-profile_1m.log 2>&1
      $RT/bin/python -m $M.profile_prefill summarize --output $R/$name/profile_1m > $L/$name-profile_1m_summary.txt 2>&1
      echo "$name profile_1m done $(date -Is)"
    fi
  done
  if [ $RETRIEVAL = 1 ]; then
    # Long-context retrieval on the nightly, stock kernels, one arm per process.
    for arm in native yarn2 yarn4; do
      $NIGHTLY/bin/python -m $M.long_retrieval --output $R/long_retrieval --arms $arm > $L/long_retrieval-$arm.log 2>&1
      echo "long_retrieval $arm done $(date -Is)"
    done
    $NIGHTLY/bin/python -m $M.long_retrieval --output $R/long_retrieval --summarize > $L/long_retrieval_summary.txt 2>&1
  fi
  echo "ALL_DONE $(date -Is)"
  ;;
*) echo "usage: nightly.sh setup|run"; exit 2 ;;
esac

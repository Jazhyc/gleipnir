# Sourced by setup.sh and trial.sh: paths and environment on the Lambda host.
cd ~/gleipnir
export RT=$HOME/vllm036 C=$HOME/cache/gleipnir2_h100 MODEL=${MODEL:-$HOME/merged/s2-fp8}
export HF_HOME=$HOME/hf HF_HUB_DISABLE_TELEMETRY=1 HF_XET_HIGH_PERFORMANCE=1
export CUDA_HOME=/usr/local/cuda-13.0 PYTHONPATH=$PWD/src:$PWD PYTHONUNBUFFERED=1
export PATH=$RT/bin:$HOME/.local/bin:$CUDA_HOME/bin:/usr/bin:/bin
export VLLM_CACHE_ROOT=$C/vllm TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton
export FLASHINFER_WORKSPACE_BASE=$C/flashinfer VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export GLEIPNIR_CANONICAL_TOPK=${TOPK:-stock} GLEIPNIR_CANONICAL_SETTLE=${SETTLE:-split}
export GLEIPNIR_GIGATOKEN_JSON=$C/gigatoken/qwen4-tokenizer.json
L=logs/lambda/gleipnir2_h100 R=results/gleipnir2_h100
mkdir -p $L $R $C

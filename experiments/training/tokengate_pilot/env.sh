# Environment of every command on the host: source it from the repository root.
export HF_HOME=/root/hf-qwen4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/root/qwen4-train/bin:/usr/local/cuda-13.0/bin:$PATH
export PYTHONPATH=$PWD/.cache/kernels/flashqla-da06429:$PWD/src:$PWD PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FLA_DISABLE_BACKEND_DISPATCH=1 USE_HUB_KERNELS=0 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_CACHE_DIR=/root/cache/inductor TRITON_CACHE_DIR=/root/cache/triton
export TILELANG_CACHE_DIR=/root/cache/tilelang TVM_CACHE_DIR=/root/cache/tvm
SNAPSHOT=/root/hf-qwen4/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8

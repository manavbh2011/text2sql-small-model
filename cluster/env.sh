# Shared settings for cluster jobs. Everything (env, caches, data, outputs) lives under ROOT,
# which is on /bigtemp because the home directory quota is nearly full.
export ROOT=/bigtemp/hmn2av/text2sql-nathan
export ENV=$ROOT/envs/t2s
export CODE=$ROOT/code
export HF_HOME=$ROOT/.cache/hf
export XDG_CACHE_HOME=$ROOT/.cache
export PIP_CACHE_DIR=$ROOT/.cache/pip
export CONDA_PKGS_DIRS=$ROOT/.cache/conda_pkgs
export TRITON_CACHE_DIR=$ROOT/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=$ROOT/.cache/inductor
export VLLM_CACHE_ROOT=$ROOT/.cache/vllm
export FLASHINFER_WORKSPACE_BASE=$ROOT/.cache/flashinfer
source /etc/profile.d/modules.sh 2>/dev/null || true
# vLLM's FlashInfer sampler compiles a kernel on first start and needs nvcc.
module load cuda/12.8.1 2>/dev/null && export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export PATH=$ENV/bin:$PATH
cd $CODE

#!/bin/bash
# Build one of the two Python environments.
#
#   env/build.sh main  <prefix>    sampling (vLLM), judges, measures, figures
#   env/build.sh train <prefix>    training with the Mamba and gated-delta kernels (Triton 3.7.1; no vLLM
#                                  flash-attention kernels package, which breaks the import of mamba_ssm)
#
# Python 3.12.13 comes from conda when conda is on PATH, otherwise from python3.12 -m venv. Every package is
# installed at the version of env/requirements-<kind>.lock without dependency resolution (wheels for
# CUDA 12.8; the QFD library from its git commit, which needs git). The train environment compiles
# causal_conv1d and mamba_ssm from their PyPI source archives
# with nvcc 12.8: taken from $CUDA_HOME if set, otherwise installed with conda next to the prefix.
# The script ends by importing the stack and comparing the installed versions with the lock.
set -euo pipefail

kind=${1:?usage: build.sh main|train <prefix>}
prefix=${2:?usage: build.sh main|train <prefix>}
here=$(cd "$(dirname "$0")" && pwd)
lock=$here/requirements-$kind.lock
[ -f "$lock" ] || { echo "unknown environment: $kind" >&2; exit 2; }
[ -e "$prefix" ] && { echo "$prefix exists" >&2; exit 2; }

PYTHON_VERSION=3.12.13
PIP_VERSION=$(sed -n 's/^pip==//p' "$lock")
TORCH_INDEX=https://download.pytorch.org/whl/cu128
PYPI=https://files.pythonhosted.org/packages
CAUSAL_CONV1D=causal_conv1d-1.7.0.tar.gz
CAUSAL_CONV1D_URL=$PYPI/f4/d1/eba27735f31bd5527d39a3c7f693e6ded7b844cab275db719a15ad37b6cd
CAUSAL_CONV1D_SHA256=3202758494eaa7b597ce1c282dfa188889506bfcb92cad3c407d26736bfcd32b
MAMBA_SSM=mamba_ssm-2.3.2.post1.tar.gz
MAMBA_SSM_URL=$PYPI/af/48/aa7bec0efc7453fa0512276c0069c854bf684219050294266534bfef34bb
MAMBA_SSM_SHA256=104cc47e9101e5401a675fa2b784f2952b9b037f3b1dd83b5ac544394e95d028

# Packages in the user site would shadow the environment's; pip's downloads (several GB) go next to the
# prefix, not to a small /tmp.
export PYTHONNOUSERSITE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
work=$prefix.build
mkdir -p "$work"
export TMPDIR=$work

if command -v conda >/dev/null; then
    conda create -y -p "$prefix" "python=$PYTHON_VERSION" "pip=$PIP_VERSION"
    # conda's own copies of these would be mixed with the locked versions installed by pip
    conda remove -y -p "$prefix" --force setuptools wheel packaging
else
    python3.12 -m venv "$prefix"
    "$prefix/bin/python" -m pip install "pip==$PIP_VERSION"
fi
py=$prefix/bin/python
[ "$($py -c 'import platform; print(platform.python_version())')" = "$PYTHON_VERSION" ] ||
    echo "warning: Python is not $PYTHON_VERSION" >&2

grep -v -e '^pip==' -e '^causal_conv1d==' -e '^mamba_ssm==' "$lock" > "$work/wheels.txt"
$py -m pip install --no-deps --retries 8 --timeout 120 --extra-index-url $TORCH_INDEX -r "$work/wheels.txt"

if [ "$kind" = train ]; then
    if [ -z "${CUDA_HOME:-}" ] || [ ! -x "$CUDA_HOME/bin/nvcc" ]; then
        CUDA_HOME=$prefix.cuda
        conda create -y -p "$CUDA_HOME" -c nvidia/label/cuda-12.8.1 -c conda-forge --override-channels \
            cuda-nvcc cuda-cudart-dev cuda-cccl cuda-nvrtc-dev libcusparse-dev libcublas-dev \
            libcusolver-dev cuda-profiler-api
    fi
    export CUDA_HOME PATH=$CUDA_HOME/bin:$prefix/bin:$PATH
    # the conda packages keep headers and libraries under targets/
    if [ -d "$CUDA_HOME/targets/x86_64-linux/include" ]; then
        export CPATH=$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}
        export LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
    fi
    nvcc --version | tail -2
    (
        cd "$work"
        curl -sSLO "$CAUSAL_CONV1D_URL/$CAUSAL_CONV1D"
        curl -sSLO "$MAMBA_SSM_URL/$MAMBA_SSM"
        echo "$CAUSAL_CONV1D_SHA256  $CAUSAL_CONV1D" | sha256sum -c -
        echo "$MAMBA_SSM_SHA256  $MAMBA_SSM" | sha256sum -c -
        # compiled against the installed torch (no build isolation); sm_90 covers H100 and H200
        export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0} MAX_JOBS=${MAX_JOBS:-8} NVCC_THREADS=2
        export CAUSAL_CONV1D_FORCE_BUILD=TRUE CAUSAL_CONV1D_FORCE_CXX11_ABI=TRUE
        export MAMBA_FORCE_BUILD=TRUE MAMBA_FORCE_CXX11_ABI=TRUE
        $py -m pip install --no-build-isolation --no-deps "$CAUSAL_CONV1D"
        $py -m pip install --no-build-isolation --no-deps "$MAMBA_SSM"
    )
fi

if [ "$kind" = main ]; then
    $py - <<'PY'
import torch, transformers, triton, vllm
from vllm import LLM, SamplingParams
import vllm.lora.request, vllm.v1.sample.ops.topk_topp_sampler
import sacrebleu
import value_steer.qfd.worker
print("imports ok:", torch.__version__, vllm.__version__, transformers.__version__, triton.__version__)
PY
else
    $py - <<'PY'
import importlib.util
import torch, transformers, triton, fla, fla.layers, mamba_ssm, causal_conv1d
import causal_conv1d_cuda, selective_scan_cuda
from causal_conv1d import causal_conv1d_fn
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
import transformers.models.qwen3_5.modeling_qwen3_5 as qwen
assert importlib.util.find_spec("quack") is None
assert qwen.chunk_gated_delta_rule.__module__.startswith("fla"), "gated-delta layers do not use fla"
print("imports ok:", torch.__version__, triton.__version__, mamba_ssm.__version__, causal_conv1d.__version__)
PY
fi

$py -m pip list --format=freeze > "$work/installed.txt"
# the QFD library is installed from its git commit: compare its source line (pip freeze), not its version
qfd_lib=$($py -m pip freeze | grep '^value-steer @ ' || true)
[ -n "$qfd_lib" ] && sed -i "s|^value-steer==.*|$qfd_lib|" "$work/installed.txt"
diff "$lock" "$work/installed.txt" && echo "BUILD_OK $kind $prefix (installed versions equal the lock)"

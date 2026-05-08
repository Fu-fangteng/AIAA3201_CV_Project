#!/bin/bash
# VSR 项目环境创建脚本
# 用法: bash setup_env.sh [ENV_NAME]
# 默认环境名: vsr
# 在 vsr_project/ 目录下执行即可，脚本自动创建并完整配置 conda 环境

set -euo pipefail

ENV_NAME="${1:-vsr}"
PYTHON_VER="3.10"

echo "========================================"
echo " VSR Environment Setup"
echo " Environment : $ENV_NAME  |  Python $PYTHON_VER"
echo "========================================"

# ---- Step 0: 检查并初始化 conda ----
echo ""
echo "[0/6] Checking conda..."
if ! command -v conda &>/dev/null; then
    echo "[ERROR] conda not found."
    echo "  HPC: try 'module load miniconda3' or 'module load anaconda3' first."
    exit 1
fi
CONDA_BASE=$(conda info --base)
# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"
echo "  conda base: $CONDA_BASE"

# ---- Step 1: 创建 / 复用 conda 环境 ----
echo ""
echo "[1/6] Setting up conda environment '$ENV_NAME'..."
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "  '$ENV_NAME' already exists — reusing."
else
    conda create -n "$ENV_NAME" python="$PYTHON_VER" -y
    echo "  '$ENV_NAME' created."
fi
conda activate "$ENV_NAME"
echo "  Active: $(which python)  ($(python --version 2>&1))"

# ---- Step 2: PyTorch（自动匹配 CUDA 版本）----
echo ""
echo "[2/6] Installing PyTorch..."

CUDA_VER="none"
if command -v nvcc &>/dev/null; then
    CUDA_VER=$(nvcc --version 2>/dev/null | grep -oP 'release \K[0-9]+\.[0-9]+' | head -1 || echo "none")
elif command -v nvidia-smi &>/dev/null; then
    CUDA_VER=$(nvidia-smi 2>/dev/null | grep -oP 'CUDA Version: \K[0-9]+\.[0-9]+' | head -1 || echo "none")
fi
echo "  Detected CUDA: $CUDA_VER"

CUDA_MAJOR=$(echo "$CUDA_VER" | cut -d. -f1)
CUDA_MINOR=$(echo "$CUDA_VER" | cut -d. -f2)

if [[ "$CUDA_VER" == "none" ]]; then
    echo "  No GPU — installing CPU-only PyTorch"
    TORCH_URL="https://download.pytorch.org/whl/cpu"
elif [[ "$CUDA_MAJOR" == "12" ]] && [[ "$CUDA_MINOR" =~ ^[0-9]+$ ]] && [[ "$CUDA_MINOR" -ge "4" ]]; then
    echo "  CUDA $CUDA_VER → cu124 wheels"
    TORCH_URL="https://download.pytorch.org/whl/cu124"
elif [[ "$CUDA_MAJOR" == "12" ]]; then
    echo "  CUDA $CUDA_VER → cu121 wheels"
    TORCH_URL="https://download.pytorch.org/whl/cu121"
else
    # CUDA 11.x 或其他旧版本
    echo "  CUDA $CUDA_VER → cu118 wheels"
    TORCH_URL="https://download.pytorch.org/whl/cu118"
fi

pip install torch torchvision torchaudio --index-url "$TORCH_URL"

# ---- Step 3: 通用视觉 / 数据包 ----
echo ""
echo "[3/6] Installing vision & data packages..."
pip install \
    "numpy<2.0" \
    opencv-python \
    scikit-image \
    scipy \
    matplotlib \
    tqdm \
    pillow \
    imageio \
    tifffile \
    pytorch-msssim \
    pyyaml \
    requests \
    lpips

# ---- Step 4: basicsr（绕过已下架的 tb-nightly）----
# basicsr==1.4.2 的 setup.py 硬写了 tb-nightly 依赖，该包已从 PyPI 下架。
# 解法：先手动装所有等价依赖，再 --no-deps 装 basicsr 本体，跳过损坏的依赖声明。
echo ""
echo "[4/6] Installing basicsr (tb-nightly workaround)..."
pip install tensorboard yapf addict future lmdb
pip install "basicsr==1.4.2" --no-deps

# ---- Step 5: Part 2/3 额外依赖 ----
# 安装顺序严格串行，避免 pip 多包联合解析时的回溯：
#   1) facexlib 先装好，后续包的依赖解析器直接发现它已满足，无需回溯
#   2) gfpgan>=1.3.5：0.2.x 版本的 setup.py 在构建期 import facexlib，
#      若 facexlib 尚未装好则立即报错；>=1.3.5 过滤掉全部旧版本
#   3) realesrgan --no-deps：它的所有依赖在前几步已全部装好，
#      加 --no-deps 防止 pip 试图升级或重装 basicsr
echo ""
echo "[5/6] Installing Part2/3 deps (realesrgan, torchdiffeq)..."
pip install facexlib
# gfpgan 1.3.x 同样声明依赖 tb-nightly（已下架），与 basicsr 同款问题。
# 解法：所有 runtime 依赖已在前序步骤装好，直接 --no-deps 跳过损坏的声明。
pip install "gfpgan>=1.3.5" --no-deps
pip install realesrgan --no-deps
pip install torchdiffeq

# ---- Step 6: 验证 ----
echo ""
echo "[6/6] Verifying installation..."
python - "$ENV_NAME" <<'PYEOF'
import sys
env_name = sys.argv[1] if len(sys.argv) > 1 else "vsr"
ok = True

def check(label, fn):
    global ok
    try:
        fn()
    except Exception as e:
        print(f"  [FAIL] {label}: {e}")
        ok = False

def chk_torch():
    import torch
    cuda = torch.cuda.is_available()
    dev  = torch.cuda.get_device_name(0) if cuda else "N/A"
    print(f"  torch        {torch.__version__}  CUDA={cuda}  ({dev})")

def chk_cv2():
    import cv2; print(f"  opencv       {cv2.__version__}")

def chk_skimage():
    import skimage; print(f"  scikit-image {skimage.__version__}")

def chk_lpips():
    import lpips; print(f"  lpips        OK")

def chk_basicsr():
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from basicsr.archs.basicvsrpp_arch import BasicVSRPlusPlus
    print(f"  basicsr      OK (RRDBNet + BasicVSRPlusPlus)")

def chk_realesrgan():
    from realesrgan import RealESRGANer; print(f"  realesrgan   OK")

def chk_torchdiffeq():
    import torchdiffeq; print(f"  torchdiffeq  OK")

def chk_misc():
    import tqdm, yaml, scipy, numpy, matplotlib
    print(f"  tqdm/yaml/scipy/numpy/matplotlib  OK")

for label, fn in [
    ("torch",        chk_torch),
    ("opencv",       chk_cv2),
    ("scikit-image", chk_skimage),
    ("lpips",        chk_lpips),
    ("basicsr",      chk_basicsr),
    ("realesrgan",   chk_realesrgan),
    ("torchdiffeq",  chk_torchdiffeq),
    ("misc",         chk_misc),
]:
    check(label, fn)

print("")
if ok:
    print("========================================")
    print(f" All packages OK!")
    print(f" Run: conda activate {env_name}")
    print("========================================")
else:
    print("========================================")
    print(" Some packages FAILED. See [FAIL] lines above.")
    print("========================================")
    sys.exit(1)
PYEOF

echo ""
echo "Setup complete! To use the environment:"
echo "  conda activate $ENV_NAME"

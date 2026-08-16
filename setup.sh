#!/bin/bash
# DrawForge 快速安装脚本 (Linux/Mac)

set -e

echo "============================================================"
echo "DrawForge 快速安装"
echo "============================================================"
echo

# 检查 Python
if ! command -v python3 &> /dev/null; then
    echo "[错误] 未找到 Python3，请先安装 Python 3.8+"
    echo "Ubuntu/Debian: sudo apt install python3 python3-pip"
    echo "Mac: brew install python"
    exit 1
fi

echo "[1/4] 检查 PyTorch..."
python3 -c "import torch; print(f'  PyTorch {torch.__version__}')" 2>/dev/null || {
    echo "  [安装] PyTorch..."
    pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu118
}

echo
echo "[2/4] 安装 Python 依赖..."
pip3 install -r requirements.txt

echo
echo "[3/4] 下载模型..."
python3 download_models.py

echo
echo "[4/4] 验证安装..."
python3 -c "from src.grounding_dino_sam import GroundingDINOSegmenter; print('✓ 分割器导入成功')"

echo
echo "============================================================"
echo "安装完成！"
echo "============================================================"
echo
echo "下一步:"
echo "  1. 测试分割器: python3 test_grounding_dino.py test_images/circuit.png"
echo "  2. 运行完整流水线: python3 -m src.main --image test_images/circuit.png"
echo "  3. 查看文档: cat ARCHITECTURE_UPGRADE.md"

@echo off
REM DrawForge 快速安装脚本 (Windows)

echo ============================================================
echo DrawForge 快速安装
echo ============================================================
echo.

REM 检查 Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到 Python，请先安装 Python 3.8+
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [1/4] 检查 PyTorch...
python -c "import torch; print(f'  PyTorch {torch.__version__}')" 2>nul
if errorlevel 1 (
    echo  [安装] PyTorch...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
)

echo.
echo [2/4] 安装 Python 依赖...
pip install -r requirements.txt

echo.
echo [3/4] 下载模型...
python download_models.py

echo.
echo [4/4] 验证安装...
python -c "from src.grounding_dino_sam import GroundingDINOSegmenter; print('✓ 分割器导入成功')"

echo.
echo ============================================================
echo 安装完成！
echo ============================================================
echo.
echo 下一步:
echo   1. 测试分割器: python test_grounding_dino.py test_images/circuit.png
echo   2. 运行完整流水线: python -m src.main --image test_images/circuit.png
echo   3. 查看文档: cat ARCHITECTURE_UPGRADE.md
echo.
echo 快捷命令:
echo   Windows: setup.bat
echo   Linux/Mac: bash setup.sh
echo.
pause

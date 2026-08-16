"""
下载 Grounding DINO 和 MobileSAM 模型
"""

import os
import sys
import requests
from pathlib import Path
from tqdm import tqdm


def download_file(url: str, save_path: str, description: str = ""):
    """下载文件（支持进度条）"""
    try:
        print(f"\n下载 {description}...")
        print(f"  URL: {url}")
        print(f"  保存到: {save_path}")

        # 创建目录
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

        # 下载
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()

        # 获取文件大小
        total_size = int(response.headers.get('content-length', 0))

        # 写入文件
        with open(save_path, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc=description) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

        print(f"  ✓ 下载完成: {save_path}")
        return True

    except Exception as e:
        print(f"  ✗ 下载失败: {e}")
        return False


def download_grounding_dino():
    """下载 Grounding DINO 模型"""
    url = "https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth"
    save_path = "models/groundingdino_swint_ogc.pth"

    if os.path.exists(save_path):
        print(f"✓ Grounding DINO 模型已存在: {save_path}")
        return True

    return download_file(url, save_path, "Grounding DINO 模型")


def download_mobile_sam():
    """下载 MobileSAM 模型"""
    url = "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"
    save_path = "models/mobile_sam.pt"

    if os.path.exists(save_path):
        print(f"✓ MobileSAM 模型已存在: {save_path}")
        return True

    return download_file(url, save_path, "MobileSAM 模型")


def install_dependencies():
    """安装 Python 依赖"""
    print("\n安装 Python 依赖...")

    # 检查 PyTorch
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            print(f"    GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("    ⚠ CUDA 不可用，将使用 CPU")
    except ImportError:
        print("  ✗ PyTorch 未安装")
        print("    请运行: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")

    # 安装其他依赖
    deps = [
        "groundingdino-py",
        "supervision",
        "onnxruntime-gpu",
        "opencv-python",
        "numpy",
        "Pillow",
        "tqdm",
        "requests"
    ]

    for dep in deps:
        try:
            __import__(dep.replace("-", "_").split("[")[0])
            print(f"  ✓ {dep}")
        except ImportError:
            print(f"  ✗ {dep} 未安装")
            os.system(f"pip install {dep}")

    return True


def main():
    """主函数"""
    print("=" * 60)
    print("DrawForge 模型下载器")
    print("=" * 60)
    print("\n配置:")
    print(f"  工作目录: {os.getcwd()}")
    print(f"  Python: {sys.executable}")
    print()

    # 创建模型目录
    os.makedirs("models", exist_ok=True)

    # 下载模型
    success = True
    success &= download_grounding_dino()
    success &= download_mobile_sam()

    # 安装依赖
    install_dependencies()

    print("\n" + "=" * 60)
    if success:
        print("✓ 所有模型下载完成！")
        print("\n下一步:")
        print("  1. 测试分割器: python test_grounding_dino.py <图片路径>")
        print("  2. 运行完整流水线: python -m src.main --image <图片路径>")
    else:
        print("⚠ 部分模型下载失败，请检查网络连接")
        print("\n手动下载链接:")
        print("  Grounding DINO: https://huggingface.co/ShilongLiu/GroundingDINO")
        print("  MobileSAM: https://github.com/ChaoningZhang/MobileSAM")

    print("=" * 60)


if __name__ == "__main__":
    main()

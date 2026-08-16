"""
单张图片测试脚本
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import DrawForgePipeline
from src.config import load_config


def test_single_image(image_path: str, use_image_bed: bool = True):
    """测试处理单张图片"""
    # 加载配置
    config = load_config()

    # 创建流水线
    pipeline = DrawForgePipeline(config, use_image_bed=use_image_bed)

    # 处理图片
    try:
        xml_content = pipeline.process(image_path)
        print("\n✓ 测试成功!")
        return True
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python test_single_image.py <图片路径> [--no-image-bed]")
        print("示例: python test_single_image.py test.png")
        print("      python test_single_image.py test.png --no-image-bed")
        sys.exit(1)

    image_path = sys.argv[1]
    use_image_bed = "--no-image-bed" not in sys.argv

    success = test_single_image(image_path, use_image_bed)
    sys.exit(0 if success else 1)

"""
DrawForge 主入口
"""

import argparse
import sys
from pathlib import Path

from .pipeline import DrawForgePipeline
from .config import load_config


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="DrawForge - 将图片转换成可编辑的 DrawIO 图表",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m src.main --image input.png
  python -m src.main --image input.jpg --output diagram.drawio
  python -m src.main --image input.png --config configs/config.json
        """
    )

    parser.add_argument(
        "--image", "-i",
        required=True,
        help="输入图像路径"
    )

    parser.add_argument(
        "--output", "-o",
        help="输出 DrawIO 文件路径（默认与输入文件同名）"
    )

    parser.add_argument(
        "--config", "-c",
        help="配置文件路径"
    )

    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        help="计算设备（默认: cuda）"
    )

    parser.add_argument(
        "--no-image-bed",
        action="store_true",
        help="禁用图床上传，使用 base64 编码"
    )

    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    # 覆盖配置
    if args.device:
        config.sam3.device = args.device

    # 创建流水线
    use_image_bed = not args.no_image_bed
    pipeline = DrawForgePipeline(config, use_image_bed=use_image_bed)

    # 处理图像
    try:
        pipeline.process(args.image, args.output)
    except FileNotFoundError as e:
        print(f"✗ 错误: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"✗ 处理失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

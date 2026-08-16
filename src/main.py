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
  # 使用 Grounding DINO（推荐）
  python -m src.main --image input.png --segmenter grounding_dino

  # 使用旧版 SAM3
  python -m src.main --image input.png --segmenter sam3

  # 自定义文本提示
  python -m src.main --image circuit.png --text-prompt "resistor . capacitor . transistor"

  # 其他选项
  python -m src.main --image input.jpg --output diagram.drawio --device cpu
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
        "--segmenter",
        choices=["grounding_dino", "sam3"],
        default="grounding_dino",
        help="分割器类型（默认: grounding_dino）"
    )

    parser.add_argument(
        "--text-prompt", "-t",
        help="文本提示（仅对 grounding_dino 有效）"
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
        config.grounding_dino.device = args.device
        config.mobile_sam.device = args.device

    # 创建流水线
    use_image_bed = not args.no_image_bed
    pipeline = DrawForgePipeline(
        config,
        use_image_bed=use_image_bed,
        segmenter_type=args.segmenter,
        text_prompt=args.text_prompt
    )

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

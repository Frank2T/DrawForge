"""
图床上传测试脚本
"""

import sys
import json
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from src.image_bed import upload_image, get_cdn_url


def test_upload(image_path: str):
    """测试图床上传"""
    print(f"\n{'='*60}")
    print("DrawForge 图床测试")
    print(f"{'='*60}\n")

    # 验证文件
    if not Path(image_path).exists():
        print(f"✗ 文件不存在: {image_path}")
        return False

    print(f"📁 上传文件: {image_path}")
    print(f"📦 文件大小: {Path(image_path).stat().st_size / 1024:.2f} KB")
    print()

    # 上传
    print("⬆️  上传中...")
    result = upload_image(image_path, use_temp=True)

    print()
    if result['success']:
        print("✓ 上传成功!")
        print(f"  CDN URL:   {result['cdn_url']}")
        print(f"  GitHub 路径: {result['github_path']}")
        print()
        print("📋 复制此 URL 用于 GPT Vision:")
        print(f"   {result['cdn_url']}")
        return True
    else:
        print(f"✗ 上传失败: {result.get('error')}")
        return False


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python test_image_bed.py <图片路径>")
        print("示例: python test_image_bed.py test.png")
        sys.exit(1)

    image_path = sys.argv[1]
    success = test_upload(image_path)
    sys.exit(0 if success else 1)

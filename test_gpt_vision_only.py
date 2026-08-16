"""单独测试 GPT Vision API"""
import sys
sys.path.insert(0, r'E:\DrawForge')

from src.gpt_vision import GPTVisionAnalyzer
from src.config import load_config

config = load_config()
analyzer = GPTVisionAnalyzer(
    api_base=config.openai.api_base,
    api_key=config.openai.api_key,
    model=config.openai.model,
    max_tokens=2048
)

image_path = r"E:\ClaudeTelegram\.cc-connect\attachments\1770\img_1786878044638_0.jpg"
print(f"测试 GPT Vision API 调用...")
print(f"图片: {image_path}")

try:
    analysis = analyzer.analyze_image(image_path, [])
    print(f"\n✓ 成功!")
    print(f"识别元素数: {len(analysis.get('elements', []))}")
except Exception as e:
    print(f"\n✗ 失败: {e}")
    import traceback
    traceback.print_exc()

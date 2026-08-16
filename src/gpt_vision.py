"""
GPT Vision 图像理解模块
使用 OpenAI API 进行图像分析
"""

import base64
import json
from pathlib import Path
from typing import Dict, List, Optional
import httpx


class GPTVisionAnalyzer:
    """GPT Vision 分析器 - 理解图像内容并生成结构化描述"""

    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str = "gpt-5.6-luna",
        max_tokens: int = 4096
    ):
        import os

        # 使用系统代理
        proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('HTTP_PROXY')
        self.client = httpx.Client(
            base_url=api_base,
            headers={
                'Authorization': f'Bearer {api_key}',
                'Content-Type': 'application/json'
            },
            proxy=proxy,
            verify=False,
            timeout=120.0
        )
        self.model = model
        self.max_tokens = max_tokens

    def encode_image(self, image_path: str, max_size: int = 800) -> str:
        """将图像编码为 base64（自动压缩）"""
        from PIL import Image
        import io

        img = Image.open(image_path)
        img.thumbnail((max_size, max_size))
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def analyze_image(
        self,
        image_path: str,
        elements: List[Dict],
        image_url: str = None
    ) -> Dict:
        """分析图像并生成结构化描述"""
        # 使用图床URL或本地base64
        if image_url:
            image_content = {
                "type": "image_url",
                "image_url": {"url": image_url}
            }
        else:
            base64_image = self.encode_image(image_path)
            image_content = {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
            }

        # 构建元素描述
        elements_desc = ""
        for i, elem in enumerate(elements):
            bbox = elem['bbox']
            elements_desc += f"元素 {i+1}: 位置 [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]\n"

        # 构建 prompt
        prompt = f"""请分析这张图片并生成 DrawIO 图表的结构化描述。

图片中检测到 {len(elements)} 个元素：
{elements_desc}

请输出 JSON 格式的描述，包含以下信息：

{{
  "title": "图表标题（如果有的话）",
  "elements": [
    {{
      "id": "element_1",
      "type": "rectangle|ellipse|diamond|arrow|text|line|group",
      "bbox": [x, y, width, height],
      "style": {{
        "fill_color": "#颜色",
        "stroke_color": "#颜色",
        "font_color": "#颜色",
        "font_size": 字号,
        "text": "文本内容",
        "line_width": 线宽
      }},
      "connections": [
        {{
          "target_id": "目标元素ID",
          "type": "straight|curved",
          "label": "连接标签"
        }}
      ]
    }}
  ],
  "layout": {{
    "width": 画布宽度,
    "height": 画布高度,
    "background": "#背景色"
  }}
}}

要求：
1. 尽可能精确地识别每个元素的位置、大小、颜色和文本
2. 识别元素之间的连接关系（箭头、线条）
3. 保持原始布局比例
4. 如果有文字，精确提取文本内容
5. 颜色使用十六进制格式"""

        # 调用 API
        data = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        image_content,
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ],
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"}
        }

        response = self.client.post("/v1/chat/completions", json=data)
        response.raise_for_status()

        # 解析响应
        result = response.json()
        content = result['choices'][0]['message']['content']

        try:
            analysis = json.loads(content)
        except json.JSONDecodeError:
            # 尝试提取 JSON 部分
            import re
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                analysis = json.loads(json_match.group())
            else:
                raise ValueError(f"无法解析 API 响应: {content}")

        return analysis

    def generate_drawio_elements(self, analysis: Dict) -> List[Dict]:
        """从分析结果生成 DrawIO 元素"""
        drawio_elements = []

        for elem in analysis.get('elements', []):
            drawio_elem = {
                'id': elem.get('id', f"elem_{len(drawio_elements)}"),
                'type': elem.get('type', 'rectangle'),
                'x': elem['bbox'][0],
                'y': elem['bbox'][1],
                'width': elem['bbox'][2],
                'height': elem['bbox'][3],
                'style': elem.get('style', {}),
                'connections': elem.get('connections', [])
            }
            drawio_elements.append(drawio_elem)

        return drawio_elements

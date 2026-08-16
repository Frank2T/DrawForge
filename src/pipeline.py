"""
主处理流水线
Grounding DINO + MobileSAM 分割 → GPT Vision 理解 → DrawIO 生成
支持图床上传优化 API 调用
"""

import time
from pathlib import Path
from typing import Optional
from PIL import Image
import numpy as np

from .config import load_config, AppConfig
from .gpt_vision import GPTVisionAnalyzer
from .drawio_generator import DrawIOGenerator
from .image_bed import upload_image


class DrawForgePipeline:
    """DrawForge 处理流水线"""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        use_image_bed: bool = True,
        segmenter_type: str = "grounding_dino",
        text_prompt: Optional[str] = None
    ):
        """
        初始化流水线

        Args:
            config: 配置对象
            use_image_bed: 是否使用图床
            segmenter_type: 分割器类型 ('sam3' 或 'grounding_dino')
            text_prompt: 文本提示（仅对 grounding_dino 有效）
        """
        self.config = config or load_config()
        self.use_image_bed = use_image_bed
        self.segmenter_type = segmenter_type
        self.text_prompt = text_prompt
        self._segmenter = None
        self._analyzer = None

    @property
    def segmenter(self):
        """懒加载分割器"""
        if self._segmenter is None:
            if self.segmenter_type == "grounding_dino":
                # 使用 Grounding DINO + MobileSAM
                from .grounding_dino_sam import GroundingDINOSegmenter
                self._segmenter = GroundingDINOSegmenter(
                    grounding_dino_checkpoint=self.config.grounding_dino.model_checkpoint,
                    mobile_sam_checkpoint=self.config.mobile_sam.model_path,
                    device=self.config.grounding_dino.device,
                    gpu_mem_limit=self.config.grounding_dino.gpu_mem_limit,
                    input_size=self.config.mobile_sam.input_size
                )
            else:
                # 使用旧版 SAM3 (ONNX)
                from .sam3_segmenter import SAM3Segmenter
                self._segmenter = SAM3Segmenter(
                    vision_encoder_path=self.config.sam3.vision_encoder,
                    mask_decoder_path=self.config.sam3.mask_decoder,
                    device=self.config.sam3.device,
                    input_size=self.config.sam3.input_size
                )
        return self._segmenter

    @property
    def analyzer(self) -> GPTVisionAnalyzer:
        """懒加载 GPT Vision 分析器"""
        if self._analyzer is None:
            self._analyzer = GPTVisionAnalyzer(
                api_base=self.config.openai.api_base,
                api_key=self.config.openai.api_key,
                model=self.config.openai.model,
                max_tokens=self.config.openai.max_tokens
            )
        return self._analyzer

    def process(
        self,
        image_path: str,
        output_path: Optional[str] = None
    ) -> str:
        """
        处理图像并生成 DrawIO 文件

        Args:
            image_path: 输入图像路径
            output_path: 输出 DrawIO 文件路径（可选）

        Returns:
            生成的 DrawIO XML 字符串
        """
        start_time = time.time()

        # 验证输入
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"图像文件不存在: {image_path}")

        print(f"\n{'='*60}")
        print("DrawForge - 图片转 DrawIO")
        print(f"{'='*60}\n")

        # 1. 读取图像
        print(f"[1/5] 读取图像: {image_path}")
        image = np.array(Image.open(image_path).convert('RGB'))
        print(f"  ✓ 尺寸: {image.shape[1]}x{image.shape[0]}")

        # 2. 上传图床（可选，提高 API 效率）
        image_url = None
        bed_time = 0
        if self.use_image_bed:
            print(f"\n[2/5] 上传图床...")
            bed_start = time.time()
            try:
                bed_result = upload_image(str(image_path), use_temp=True)
                if bed_result['success']:
                    image_url = bed_result['cdn_url']
                    print(f"  ✓ 上传成功: {bed_result['github_path']}")
                    print(f"  ✓ CDN URL: {image_url}")
                else:
                    print(f"  ⚠ 上传失败，使用 base64: {bed_result.get('error')}")
            except Exception as e:
                print(f"  ⚠ 图床上传跳过: {e}")
            bed_time = time.time() - bed_start
            print(f"  ✓ 耗时: {bed_time:.2f}s")

        # 3. 图像分割
        print(f"\n[3/5] 图像分割 ({self.segmenter_type})...")
        seg_start = time.time()
        try:
            if self.segmenter_type == "grounding_dino":
                # 使用 Grounding DINO + MobileSAM
                text_prompt = self.text_prompt or self.segmenter.optimize_prompt_for_circuit()
                elements = self.segmenter.extract_elements(
                    image,
                    text_prompt=text_prompt,
                    box_threshold=self.config.grounding_dino.box_threshold,
                    text_threshold=self.config.grounding_dino.text_threshold,
                    min_area=100,
                    max_boxes=50
                )
            else:
                # 使用旧版 SAM3 (边缘检测 + 框提示)
                elements = self.segmenter.extract_elements(
                    image,
                    use_edge_detection=True,
                    min_area=100,
                    max_boxes=50
                )
        except Exception as e:
            print(f"  ⚠ 分割出错: {e}")
            import traceback
            traceback.print_exc()
            elements = []
        seg_time = time.time() - seg_start
        print(f"  ✓ 检测到 {len(elements)} 个元素")
        if elements:
            print(f"  ✓ 元素尺寸范围: {min(e['bbox'][2] for e in elements)}x{min(e['bbox'][3] for e in elements)} - {max(e['bbox'][2] for e in elements)}x{max(e['bbox'][3] for e in elements)}")
        print(f"  ✓ 耗时: {seg_time:.2f}s")

        # 4. GPT Vision 分析
        print(f"\n[4/5] GPT Vision 图像分析...")
        vis_start = time.time()
        # SAM3 提供的空间提示，但不作为限制
        # 让 GPT Vision 自由分析整张图像，SAM3 结果作为参考
        analysis = self.analyzer.analyze_image(str(image_path), elements, image_url=image_url)
        vis_time = time.time() - vis_start
        print(f"  ✓ 识别 {len(analysis.get('elements', []))} 个图表元素")
        if elements:
            print(f"  ✓ SAM3 提供了 {len(elements)} 个空间参考点")
        print(f"  ✓ 耗时: {vis_time:.2f}s")

        # 5. 生成 DrawIO
        print(f"\n[5/5] 生成 DrawIO XML...")
        gen_start = time.time()
        drawio_elements = self.analyzer.generate_drawio_elements(analysis)

        generator = DrawIOGenerator()
        xml_content = generator.generate(
            elements=drawio_elements,
            title=analysis.get('title', image_path.stem),
            layout=analysis.get('layout')
        )
        gen_time = time.time() - gen_start
        print(f"  ✓ 生成 {len(drawio_elements)} 个 DrawIO 元素")
        print(f"  ✓ 耗时: {gen_time:.2f}s")

        # 保存文件
        if output_path is None:
            output_path = image_path.parent / f"{image_path.stem}.drawio"

        generator.save(xml_content, str(output_path))

        # 统计
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print("✓ 处理完成!")
        print(f"{'='*60}")
        print(f"  图床上传:   {bed_time:.2f}s")
        print(f"  SAM3 分割:  {seg_time:.2f}s")
        print(f"  GPT Vision: {vis_time:.2f}s")
        print(f"  XML 生成:   {gen_time:.2f}s")
        print(f"  总耗时:     {total_time:.2f}s")
        print(f"  输出文件:   {output_path}")
        print()

        return xml_content

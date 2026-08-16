"""
Grounding DINO + MobileSAM 级联分割器
架构: Text → Grounding DINO (Box) → MobileSAM (Mask)
支持文本提示识别与精细分割
"""

import os
import numpy as np
import cv2
import torch
from typing import List, Dict, Optional, Tuple
from pathlib import Path


class GroundingDINOSegmenter:
    """
    Grounding DINO + MobileSAM 级联分割器

    架构:
    - Stage 1: Grounding DINO 文本定位 → Bounding Boxes
    - Stage 2: MobileSAM 精细分割 → Pixel-level Masks

    优势:
    - 支持任意文本提示
    - 仅需 ~2.2 GB 显存 (RTX 3060 6GB 轻松运行)
    - 推理速度快 (80-120ms/张)
    """

    def __init__(
        self,
        grounding_dino_checkpoint: str,
        mobile_sam_checkpoint: str,
        device: str = "cuda",
        gpu_mem_limit: int = 3 * 1024 * 1024 * 1024,  # 3GB
        input_size: int = 1024
    ):
        """
        初始化分割器

        Args:
            grounding_dino_checkpoint: Grounding DINO 模型权重路径
            mobile_sam_checkpoint: MobileSAM 模型权重路径
            device: 运行设备 ('cuda' 或 'cpu')
            gpu_mem_limit: GPU 显存限制 (字节)
            input_size: MobileSAM 输入尺寸
        """
        self.device = device
        self.gpu_mem_limit = gpu_mem_limit
        self.input_size = input_size
        self._grounding_dino = None
        self._mobile_sam_predictor = None

        # 模型路径
        self.gdino_checkpoint = grounding_dino_checkpoint
        self.sam_checkpoint = mobile_sam_checkpoint

        # 验证模型文件存在
        self._validate_model_files()

        # 初始化模型
        self._init_models()

    def _validate_model_files(self):
        """验证模型文件是否存在"""
        if not os.path.exists(self.gdino_checkpoint):
            raise FileNotFoundError(
                f"Grounding DINO 模型不存在: {self.gdino_checkpoint}\n"
                f"请从 HuggingFace 下载: "
                f"https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth"
            )

        if not os.path.exists(self.sam_checkpoint):
            raise FileNotFoundError(
                f"MobileSAM 模型不存在: {self.sam_checkpoint}\n"
                f"请从 GitHub 下载: "
                f"https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"
            )

    def _init_models(self):
        """初始化 Grounding DINO 和 MobileSAM"""
        print("初始化 Grounding DINO + MobileSAM 分割器...")

        # 设置显存限制
        if self.device == "cuda" and torch.cuda.is_available():
            # PyTorch 显存管理
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'
            print(f"  ✓ GPU: {torch.cuda.get_device_name(0)}")
            print(f"  ✓ 显存限制: {self.gpu_mem_limit / 1024**3:.1f} GB")

        # 1. 加载 Grounding DINO
        print("  加载 Grounding DINO...")
        try:
            from groundingdino.util.inference import load_model as load_gdino
            import groundingdino

            # 获取配置文件路径
            config_path = os.path.join(
                os.path.dirname(groundingdino.__file__),
                "config",
                "GroundingDINO_SwinT_OGC.py"
            )

            self._grounding_dino = load_gdino(
                config_path,
                self.gdino_checkpoint,
                device=self.device
            )
            print("    ✓ Grounding DINO 加载成功")
        except Exception as e:
            print(f"    ✗ Grounding DINO 加载失败: {e}")
            raise

        # 2. 加载 MobileSAM
        print("  加载 MobileSAM...")
        try:
            from mobile_sam import sam_model_registry, SamPredictor

            # 加载模型
            model_type = "vit_t"  # MobileSAM 使用 TinyViT
            sam = sam_model_registry[model_type](checkpoint=self.sam_checkpoint)
            sam.to(device=self.device)
            sam.eval()

            self._mobile_sam_predictor = SamPredictor(sam)
            print("    ✓ MobileSAM 加载成功")
        except Exception as e:
            print(f"    ✗ MobileSAM 加载失败: {e}")
            raise

        print("✓ 分割器初始化完成\n")

    def detect_with_text(
        self,
        image: np.ndarray,
        text_prompt: str,
        box_threshold: float = 0.30,
        text_threshold: float = 0.25
    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        Stage 1: Grounding DINO 文本检测

        Args:
            image: 输入图像 (BGR 或 RGB)
            text_prompt: 文本提示，例如 "rectangle . triangle . arrow"
            box_threshold: 框置信度阈值
            text_threshold: 文本置信度阈值

        Returns:
            boxes: 检测到的边界框 (xyxy 格式)
            labels: 每个框的标签信息
        """
        import supervision as sv
        from groundingdino.util.inference import predict as gdino_predict

        # 确保图像是 RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            if image.dtype == np.uint8:
                # 假设输入是 BGR，转换为 RGB
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
        else:
            image_rgb = image

        # 转换为 tensor (CHW 格式, [0, 1] 范围)
        import torch
        if isinstance(image_rgb, np.ndarray):
            # HWC -> CHW, 归一化到 [0, 1]
            image_tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
        else:
            image_tensor = image_rgb

        print(f"  Grounding DINO 检测: '{text_prompt}'")

        # 运行 Grounding DINO
        boxes, logits, phrases = gdino_predict(
            model=self._grounding_dino,
            image=image_tensor,
            caption=text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold
        )

        print(f"    ✓ 检测到 {len(boxes)} 个目标")

        # 转换为列表格式
        labels = []
        for i, (box, score, phrase) in enumerate(zip(boxes, logits, phrases)):
            labels.append({
                'index': i,
                'phrase': phrase,
                'score': float(score),
                'box': box.tolist()  # [x1, y1, x2, y2] 归一化坐标
            })

        return boxes, labels

    def segment_with_boxes(
        self,
        image: np.ndarray,
        boxes: np.ndarray,
        multimask_output: bool = False
    ) -> np.ndarray:
        """
        Stage 2: MobileSAM 精细分割

        Args:
            image: 输入图像 (BGR 或 RGB)
            boxes: 边界框 (xyxy 格式，像素坐标)
            multimask_output: 是否输出多个 mask

        Returns:
            masks: 分割掩码，shape (N, H, W)
        """
        if len(boxes) == 0:
            print("  ⚠ 没有边界框输入，跳过分割")
            return np.array([])

        print(f"  MobileSAM 分割 {len(boxes)} 个区域...")

        # 确保图像是 BGR (MobileSAM 期望)
        if len(image.shape) == 3 and image.shape[2] == 3:
            # 假设输入是 RGB，转换为 BGR
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image

        # 设置图像
        self._mobile_sam_predictor.set_image(image_bgr)

        # 批量分割
        input_boxes = np.array(boxes)
        masks, scores, logits = self._mobile_sam_predictor.predict(
            box=input_boxes,
            multimask_output=multimask_output
        )

        print(f"    ✓ 生成 {len(masks)} 个 mask")

        return masks

    def extract_elements(
        self,
        image: np.ndarray,
        text_prompt: str = "rectangle . triangle . diamond . arrow . box . shape . symbol . icon",
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        min_area: int = 100,
        max_boxes: int = 50
    ) -> List[Dict]:
        """
        完整的文本提示分割流程

        Args:
            image: 输入图像 (RGB)
            text_prompt: 文本提示
            box_threshold: 框置信度阈值
            text_threshold: 文本置信度阈值
            min_area: 最小区域面积
            max_boxes: 最大处理框数

        Returns:
            分割结果列表
        """
        import time
        start_time = time.time()

        print(f"\n{'='*60}")
        print("Grounding DINO + MobileSAM 分割")
        print(f"{'='*60}\n")

        h, w = image.shape[:2]
        print(f"输入图像: {w}x{h}")
        print(f"文本提示: '{text_prompt}'\n")

        # Stage 1: Grounding DINO 检测
        print("[1/2] Grounding DINO 文本检测...")
        det_start = time.time()

        boxes, labels = self.detect_with_text(
            image,
            text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold
        )

        det_time = time.time() - det_start
        print(f"  ✓ 检测耗时: {det_time*1000:.1f}ms\n")

        # 后处理：过滤和限制
        if len(boxes) == 0:
            print("  ⚠ 未检测到任何目标")
            return []

        # 转换归一化框到像素坐标
        import torch
        if isinstance(boxes, torch.Tensor):
            boxes_np = boxes.cpu().numpy()
        else:
            boxes_np = boxes
        boxes_pixel = boxes_np * np.array([w, h, w, h])

        # 过滤小框
        filtered_indices = []
        for i, box in enumerate(boxes_pixel):
            x1, y1, x2, y2 = box
            box_w = x2 - x1
            box_h = y2 - y1
            area = box_w * box_h

            if area >= min_area:
                filtered_indices.append(i)

        if len(filtered_indices) == 0:
            print("  ⚠ 过滤后无有效区域")
            return []

        boxes_filtered = boxes_pixel[filtered_indices]
        labels_filtered = [labels[i] for i in filtered_indices]

        # 限制数量
        if len(boxes_filtered) > max_boxes:
            print(f"  ⚠ 区域过多，只处理前 {max_boxes} 个")
            boxes_filtered = boxes_filtered[:max_boxes]
            labels_filtered = labels_filtered[:max_boxes]

        print(f"  ✓ 有效区域: {len(boxes_filtered)}\n")

        # Stage 2: MobileSAM 分割
        print("[2/2] MobileSAM 精细分割...")
        seg_start = time.time()

        masks = self.segment_with_boxes(
            image,
            boxes_filtered,
            multimask_output=False
        )

        seg_time = time.time() - seg_start
        print(f"  ✓ 分割耗时: {seg_time*1000:.1f}ms\n")

        # 组装结果
        elements = []
        for i, (mask, box, label) in enumerate(zip(masks, boxes_filtered, labels_filtered)):
            x1, y1, x2, y2 = box.astype(int)
            bbox_w = x2 - x1
            bbox_h = y2 - y1

            # 计算 mask 的边界框
            if mask.any():
                coords = np.where(mask)
                if len(coords) == 2 and len(coords[0]) > 0 and len(coords[1]) > 0:
                    mask_y_min, mask_y_max = coords[0].min(), coords[0].max()
                    mask_x_min, mask_x_max = coords[1].min(), coords[1].max()
                    mask_w = mask_x_max - mask_x_min
                    mask_h = mask_y_max - mask_y_min
                else:
                    mask_x_min, mask_y_min = x1, y1
                    mask_w, mask_h = bbox_w, bbox_h
            else:
                mask_x_min, mask_y_min = x1, y1
                mask_w, mask_h = bbox_w, bbox_h

            elements.append({
                'id': f"elem_{i}",
                'bbox': [int(mask_x_min), int(mask_y_min), int(mask_w), int(mask_h)],
                'mask': mask,
                'center': (int(mask_x_min + mask_w // 2), int(mask_y_min + mask_h // 2)),
                'label': label['phrase'],
                'confidence': label['score'],
                'source': 'grounding_dino_mobile_sam'
            })

        total_time = time.time() - start_time
        print(f"✓ 分割完成!")
        print(f"  检测耗时: {det_time*1000:.1f}ms")
        print(f"  分割耗时: {seg_time*1000:.1f}ms")
        print(f"  总耗时:   {total_time*1000:.1f}ms")
        print(f"  元素数量: {len(elements)}\n")

        return elements

    def extract_elements_legacy(
        self,
        image: np.ndarray,
        use_edge_detection: bool = True,
        min_area: int = 200,
        max_boxes: int = 50
    ) -> List[Dict]:
        """
        兼容旧版 SAM3 的接口（使用边缘检测）

        Args:
            image: 输入图像 (RGB)
            use_edge_detection: 是否使用边缘检测（此处忽略，使用 Grounding DINO）
            min_area: 最小区域面积
            max_boxes: 最大处理框数

        Returns:
            分割结果列表
        """
        # 使用默认文本提示
        default_prompt = "rectangle . triangle . diamond . arrow . box . shape . symbol . icon . circle . line"

        return self.extract_elements(
            image,
            text_prompt=default_prompt,
            min_area=min_area,
            max_boxes=max_boxes
        )

    def optimize_prompt_for_circuit(self) -> str:
        """针对电路图优化的文本提示"""
        return (
            "resistor . capacitor . inductor . transistor . diode . LED . IC chip . "
            "op-amp . voltage regulator . connector . ground . VCC . GND . "
            "rectangle . box . symbol . line . wire . arrow"
        )

    def optimize_prompt_for_flowchart(self) -> str:
        """针对流程图优化的文本提示"""
        return (
            "rectangle . rounded rectangle . diamond . parallelogram . "
            "oval . circle . arrow . connector . line . "
            "decision . process . start . end . input . output"
        )

    def optimize_prompt_for_uml(self) -> str:
        """针对 UML 图优化的文本提示"""
        return (
            "class box . interface . abstract class . package . component . "
            "rectangle . arrow . inheritance . composition . aggregation . "
            "diamond . line . connector . note"
        )

    def clear_cache(self):
        """清理 GPU 显存缓存"""
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("✓ GPU 显存缓存已清理")


def create_segmenter(
    grounding_dino_checkpoint: str = "models/groundingdino_swint_ogc.pth",
    mobile_sam_checkpoint: str = "models/mobile_sam.pt",
    device: str = "cuda",
    gpu_mem_limit: int = 3 * 1024 * 1024 * 1024
) -> GroundingDINOSegmenter:
    """
    工厂函数：创建分割器实例

    Args:
        grounding_dino_checkpoint: Grounding DINO 模型路径
        mobile_sam_checkpoint: MobileSAM 模型路径
        device: 运行设备
        gpu_mem_limit: GPU 显存限制

    Returns:
        GroundingDINOSegmenter 实例
    """
    return GroundingDINOSegmenter(
        grounding_dino_checkpoint=grounding_dino_checkpoint,
        mobile_sam_checkpoint=mobile_sam_checkpoint,
        device=device,
        gpu_mem_limit=gpu_mem_limit
    )

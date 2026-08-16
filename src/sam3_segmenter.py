"""
SAM3 图像分割模块
使用 ONNX Runtime + GPU 加速
"""

import os
import numpy as np
import cv2
from typing import List, Dict, Tuple
import onnxruntime as ort


class SAM3Segmenter:
    """SAM3 分割器 - 提取图像中的独立元素"""

    def __init__(
        self,
        vision_encoder_path: str,
        mask_decoder_path: str,
        device: str = "cuda",
        input_size: int = 1008
    ):
        self.input_size = input_size
        self.device = device

        # 添加 CUDA DLL 路径
        cuda_paths = [
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin",
        ]
        for p in cuda_paths:
            if os.path.exists(p) and p not in os.environ.get('PATH', ''):
                os.add_dll_directory(p)
                os.environ['PATH'] = p + ';' + os.environ.get('PATH', '')

        # 选择 Provider
        if device == "cuda":
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            providers = ['CPUExecutionProvider']

        # 加载模型
        print(f"加载 Vision Encoder: {vision_encoder_path}")
        self.encoder = ort.InferenceSession(vision_encoder_path, providers=providers)
        print(f"  Provider: {self.encoder.get_providers()}")

        print(f"加载 Mask Decoder: {mask_decoder_path}")
        self.decoder = ort.InferenceSession(mask_decoder_path, providers=providers)
        print(f"  Provider: {self.decoder.get_providers()}")

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """预处理图像为模型输入格式"""
        # 调整尺寸
        resized = cv2.resize(image, (self.input_size, self.input_size))

        # 归一化
        tensor = resized.astype(np.float32) / 255.0
        tensor = (tensor - 0.5) / 0.5

        # 转换为 CHW 格式
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)

        return tensor

    def encode_image(self, image_tensor: np.ndarray) -> List[np.ndarray]:
        """使用 Vision Encoder 提取图像特征"""
        input_name = self.encoder.get_inputs()[0].name
        features = self.encoder.run(None, {input_name: image_tensor})
        return features

    def segment_with_points(
        self,
        features: List[np.ndarray],
        points: np.ndarray,
        labels: np.ndarray
    ) -> np.ndarray:
        """使用点提示进行分割"""
        # 构建 feed
        feed = {
            "image_embeddings.0": features[0],
            "image_embeddings.1": features[1],
            "image_embeddings.2": features[2],
            "input_points": points,
            "input_labels": labels,
            "input_boxes": np.zeros((1, 1, 4), dtype=np.float32),
        }

        # 运行解码器
        outputs = self.decoder.run(None, feed)
        return outputs[0]  # masks

    def segment_with_boxes(
        self,
        features: List[np.ndarray],
        boxes: np.ndarray
    ) -> np.ndarray:
        """使用边界框提示进行分割"""
        # 构建 feed
        feed = {
            "image_embeddings.0": features[0],
            "image_embeddings.1": features[1],
            "image_embeddings.2": features[2],
            "input_points": np.zeros((1, 1, 1, 2), dtype=np.float32),
            "input_labels": np.zeros((1, 1, 1), dtype=np.int64),
            "input_boxes": boxes,
        }

        # 运行解码器
        outputs = self.decoder.run(None, feed)
        return outputs[0]  # masks

    def extract_elements(self, image: np.ndarray) -> List[Dict]:
        """提取图像中的所有元素"""
        # 预处理
        tensor = self.preprocess_image(image)

        # 编码
        features = self.encode_image(tensor)

        # 使用网格点进行自动分割
        h, w = image.shape[:2]
        elements = []

        # 生成网格点
        grid_size = 32
        for y in range(0, h, grid_size):
            for x in range(0, w, grid_size):
                # 创建点提示
                points = np.array([[[[x, y]]]], dtype=np.float32)
                labels = np.array([[[1]]], dtype=np.int64)

                # 分割
                masks = self.segment_with_points(features, points, labels)

                if masks is not None and len(masks) > 0:
                    mask = masks[0, 0] > 0
                    if mask.any():
                        # 计算边界框
                        coords = np.where(mask)
                        if len(coords) == 2 and len(coords[0]) > 0 and len(coords[1]) > 0:
                            y_min, y_max = coords[0].min(), coords[0].max()
                            x_min, x_max = coords[1].min(), coords[1].max()

                            # 过滤太小的区域
                            if (y_max - y_min) > 10 and (x_max - x_min) > 10:
                                elements.append({
                                    'bbox': [int(x_min), int(y_min), int(x_max), int(y_max)],
                                    'mask': mask,
                                    'center': (int((x_min + x_max) / 2), int((y_min + y_max) / 2))
                                })

        # 去重（基于 IoU）
        elements = self._deduplicate_elements(elements)

        return elements

    def _deduplicate_elements(self, elements: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        """基于 IoU 去重重叠的元素"""
        if not elements:
            return []

        # 按面积排序（从小到大）
        elements.sort(key=lambda e: (e['bbox'][2] - e['bbox'][0]) * (e['bbox'][3] - e['bbox'][1]))

        keep = []
        for elem in elements:
            is_duplicate = False
            for kept in keep:
                iou = self._calculate_iou(elem['bbox'], kept['bbox'])
                if iou > iou_threshold:
                    is_duplicate = True
                    break
            if not is_duplicate:
                keep.append(elem)

        return keep

    def _calculate_iou(self, box1: List[int], box2: List[int]) -> float:
        """计算两个边界框的 IoU"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0

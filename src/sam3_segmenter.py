"""
SAM3 图像分割模块 - 改进版
使用 ONNX Runtime + GPU 加速
策略：OpenCV 边缘检测找轮廓 + SAM3 框提示分割
"""

import os
import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
import onnxruntime as ort


class SAM3Segmenter:
    """SAM3 分割器 - 使用边缘检测 + 框提示提取元素"""

    def __init__(
        self,
        vision_encoder_path: str,
        mask_decoder_path: str,
        device: str = "cuda",
        input_size: int = 1008
    ):
        self.input_size = input_size
        self.device = device
        self.encoder = None
        self.decoder = None
        self._last_iou_scores = None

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

    def segment_with_boxes(
        self,
        features: List[np.ndarray],
        boxes: np.ndarray
    ) -> np.ndarray:
        """使用边界框提示进行分割

        Args:
            features: Vision Encoder 输出的特征
            boxes: 边界框，shape 应为 (1, num_boxes, 4) 或 (1, 1, 4)
                   格式为 [[x1, y1, x2, y2]]，坐标在模型输入尺寸空间内

        Returns:
            pred_masks: shape (batch_size, num_boxes, num_masks, H, W)
        """
        # 确保 boxes shape 正确: (batch_size, num_boxes, 4)
        if boxes.ndim == 2:
            boxes = boxes.reshape(1, -1, 4)
        elif boxes.ndim == 1:
            boxes = boxes.reshape(1, 1, 4)

        # 构建 feed
        feed = {
            "image_embeddings.0": features[0],
            "image_embeddings.1": features[1],
            "image_embeddings.2": features[2],
            "input_points": np.zeros((1, 1, 1, 2), dtype=np.float32),
            "input_labels": np.zeros((1, 1, 1), dtype=np.int64),
            "input_boxes": boxes.astype(np.float32),
        }

        # 运行解码器
        outputs = self.decoder.run(None, feed)

        # 保存 IoU scores 供后续使用
        self._last_iou_scores = outputs[0]

        return outputs[1]  # pred_masks (outputs[0] 是 iou_scores)

    def find_candidate_regions(
        self,
        image: np.ndarray,
        min_area: int = 200,
        max_area_ratio: float = 0.5,
        edge_method: str = "canny"
    ) -> List[Dict]:
        """
        使用 OpenCV 边缘检测和轮廓提取找候选区域

        Args:
            image: 输入图像 (BGR)
            min_area: 最小面积阈值
            max_area_ratio: 最大面积比例（相对于图像面积）
            edge_method: 边缘检测方法 ('canny', 'threshold', 'adaptive')

        Returns:
            候选区域列表，每个区域包含 bbox 和 contour
        """
        h, w = image.shape[:2]
        image_area = h * w
        max_area = int(image_area * max_area_ratio)

        # 转灰度
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # 边缘检测
        if edge_method == "canny":
            # 自适应阈值
            median = np.median(gray)
            lower = int(max(0, 0.66 * median))
            upper = int(min(255, 1.33 * median))
            edges = cv2.Canny(gray, lower, upper)
        elif edge_method == "threshold":
            _, edges = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:  # adaptive
            edges = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )

        # 膨胀操作连接断裂的边缘
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)

        # 查找轮廓
        contours, hierarchy = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []
        for i, contour in enumerate(contours):
            # 计算边界框
            x, y, bbox_w, bbox_h = cv2.boundingRect(contour)
            area = bbox_w * bbox_h

            # 过滤条件
            if area < min_area:
                continue
            if area > max_area:
                continue

            # 宽高比过滤（太细长的不要）
            aspect_ratio = max(bbox_w, bbox_h) / min(bbox_w, bbox_h) if min(bbox_w, bbox_h) > 0 else 0
            if aspect_ratio > 10:
                continue

            # 轮廓面积与边界框面积比（过滤噪声）
            contour_area = cv2.contourArea(contour)
            if contour_area / area < 0.1:  # 轮廓太稀疏
                continue

            candidates.append({
                'bbox': [x, y, bbox_w, bbox_h],
                'contour': contour,
                'area': area,
                'contour_area': contour_area,
                'center': (x + bbox_w // 2, y + bbox_h // 2)
            })

        # 按面积排序（从大到小）
        candidates.sort(key=lambda c: c['area'], reverse=True)

        print(f"  ✓ OpenCV 找到 {len(candidates)} 个候选区域")
        return candidates

    def merge_overlapping_boxes(
        self,
        candidates: List[Dict],
        iou_threshold: float = 0.3
    ) -> List[Dict]:
        """合并重叠的边界框"""
        if not candidates:
            return []

        # 按面积从大到小排序
        candidates.sort(key=lambda c: c['area'], reverse=True)

        merged = []
        used = set()

        for i, cand in enumerate(candidates):
            if i in used:
                continue

            # 当前框
            x1, y1, w1, h1 = cand['bbox']
            x2, y2 = x1 + w1, y1 + h1

            # 检查与后续框的重叠
            for j, other in enumerate(candidates[i+1:], start=i+1):
                if j in used:
                    continue

                ox1, oy1, ow1, oh1 = other['bbox']
                ox2, oy2 = ox1 + ow1, oy1 + oh1

                # 计算 IoU
                inter_x1 = max(x1, ox1)
                inter_y1 = max(y1, oy1)
                inter_x2 = min(x2, ox2)
                inter_y2 = min(y2, oy2)

                inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
                area1 = w1 * h1
                area2 = ow1 * oh1
                iou = inter_area / (area1 + area2 - inter_area) if (area1 + area2 - inter_area) > 0 else 0

                if iou > iou_threshold:
                    # 合并两个框
                    new_x1 = min(x1, ox1)
                    new_y1 = min(y1, oy1)
                    new_x2 = max(x2, ox2)
                    new_y2 = max(y2, oy2)

                    x1, y1 = new_x1, new_y1
                    x2, y2 = new_x2, new_y2
                    w1, h1 = x2 - x1, y2 - y1

                    used.add(j)

            merged.append({
                'bbox': [x1, y1, w1, h1],
                'area': w1 * h1,
                'center': (x1 + w1 // 2, y1 + h1 // 2)
            })
            used.add(i)

        print(f"  ✓ 合并后剩余 {len(merged)} 个区域")
        return merged

    def extract_elements(
        self,
        image: np.ndarray,
        use_edge_detection: bool = True,
        min_area: int = 200,
        max_boxes: int = 50
    ) -> List[Dict]:
        """
        提取图像中的所有元素

        Args:
            image: 输入图像 (RGB)
            use_edge_detection: 是否使用边缘检测找候选区域
            min_area: 最小区域面积
            max_boxes: 最大处理框数

        Returns:
            元素列表
        """
        # 转 BGR 给 OpenCV
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # 1. 预处理
        tensor = self.preprocess_image(image)

        # 2. 编码
        features = self.encode_image(tensor)

        h, w = image.shape[:2]
        elements = []

        if use_edge_detection:
            # 使用边缘检测找候选区域
            print("  使用边缘检测找候选区域...")
            candidates = self.find_candidate_regions(
                image_bgr,
                min_area=min_area,
                edge_method="canny"
            )

            # 合并重叠框
            candidates = self.merge_overlapping_boxes(candidates, iou_threshold=0.3)

            # 限制处理数量
            if len(candidates) > max_boxes:
                print(f"  ⚠ 候选区域过多，只处理前 {max_boxes} 个")
                candidates = candidates[:max_boxes]

            # 3. 使用框提示分割每个候选区域
            print(f"  使用 SAM3 框提示分割 {len(candidates)} 个区域...")
            for i, cand in enumerate(candidates):
                bbox = cand['bbox']
                x, y, bw, bh = bbox

                # 缩放到模型输入尺寸
                scale_x = self.input_size / w
                scale_y = self.input_size / h

                # 格式: (1, 1, 4) -> [[x1, y1, x2, y2]]
                box_normalized = np.array([[
                    [x * scale_x, y * scale_y],
                    [(x + bw) * scale_x, (y + bh) * scale_y]
                ]], dtype=np.float32).reshape(1, 1, 4)

                # 分割
                try:
                    # segment_with_boxes 返回 (batch, num_boxes, num_masks, H, W)
                    all_masks = self.segment_with_boxes(features, box_normalized)
                    iou_scores_out = self._last_iou_scores

                    if all_masks is not None and len(all_masks) > 0:
                        # 遍历每个 box 的多个 masks，选择最佳的
                        best_mask = None
                        best_iou = 0
                        best_area_ratio = 0

                        for mask_idx in range(all_masks.shape[2]):
                            mask = all_masks[0, 0, mask_idx] > 0
                            iou = iou_scores_out[0, 0, mask_idx] if iou_scores_out is not None else 0

                            if mask.any():
                                coords = np.where(mask)
                                if len(coords) == 2 and len(coords[0]) > 0 and len(coords[1]) > 0:
                                    y_min, y_max = coords[0].min(), coords[0].max()
                                    x_min, x_max = coords[1].min(), coords[1].max()

                                    # 转换回原图坐标
                                    x_min_orig = int(x_min / scale_x)
                                    x_max_orig = int(x_max / scale_x)
                                    y_min_orig = int(y_min / scale_y)
                                    y_max_orig = int(y_max / scale_y)

                                    mask_h = y_max_orig - y_min_orig
                                    mask_w = x_max_orig - x_min_orig
                                    mask_area = mask_h * mask_w

                                    # 计算 mask 面积占输入框面积的比例
                                    area_ratio = mask_area / (bw * bh) if (bw * bh) > 0 else 0

                                    # 选择标准：IoU 高且面积比例合理（0.1 ~ 0.9）
                                    if (0.1 < area_ratio < 0.9) and (iou > best_iou):
                                        best_iou = iou
                                        best_area_ratio = area_ratio
                                        best_mask = {
                                            'bbox': [x_min_orig, y_min_orig, mask_w, mask_h],
                                            'mask': mask,
                                            'center': ((x_min_orig + x_max_orig) // 2, (y_min_orig + y_max_orig) // 2),
                                            'iou': float(iou),
                                            'area_ratio': area_ratio,
                                            'source': 'edge_detection'
                                        }

                        if best_mask and best_mask['bbox'][2] > 10 and best_mask['bbox'][3] > 10:
                            elements.append(best_mask)

                except Exception as e:
                    # 跳过分割失败的区域
                    continue

                # 进度显示
                if (i + 1) % 10 == 0:
                    print(f"    已处理 {i + 1}/{len(candidates)} 个区域")

        else:
            # 原始网格点方法（不推荐）
            print("  使用网格点分割（效果较差）...")
            grid_size = 64
            for y in range(0, h, grid_size):
                for x in range(0, w, grid_size):
                    points = np.array([[[[x, y]]]], dtype=np.float32)
                    labels = np.array([[[1]]], dtype=np.int64)

                    try:
                        masks = self.decoder.run(None, {
                            "image_embeddings.0": features[0],
                            "image_embeddings.1": features[1],
                            "image_embeddings.2": features[2],
                            "input_points": points,
                            "input_labels": labels,
                            "input_boxes": np.zeros((1, 1, 4), dtype=np.float32),
                        })[0]

                        if masks is not None and len(masks) > 0:
                            mask = masks[0, 0] > 0
                            if mask.any():
                                coords = np.where(mask)
                                if len(coords) == 2 and len(coords[0]) > 0 and len(coords[1]) > 0:
                                    y_min, y_max = coords[0].min(), coords[0].max()
                                    x_min, x_max = coords[1].min(), coords[1].max()

                                    if (y_max - y_min) > 10 and (x_max - x_min) > 10:
                                        elements.append({
                                            'bbox': [int(x_min), int(y_min),
                                                     int(x_max - x_min), int(y_max - y_min)],
                                            'mask': mask,
                                            'center': (int((x_min + x_max) / 2), int((y_min + y_max) / 2)),
                                            'source': 'grid_points'
                                        })
                    except:
                        continue

        # 去重
        print(f"  分割得到 {len(elements)} 个原始元素")
        elements = self._deduplicate_elements(elements)
        print(f"  去重后剩余 {len(elements)} 个元素")

        return elements

    def _deduplicate_elements(self, elements: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        """基于 IoU 去重重叠的元素"""
        if not elements:
            return []

        # 按面积排序（从小到大）
        elements.sort(key=lambda e: e['bbox'][2] * e['bbox'][3])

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
        x2 = min(box1[0] + box1[2], box2[0] + box2[2])
        y2 = min(box1[1] + box1[3], box2[1] + box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = box1[2] * box1[3]
        area2 = box2[2] * box2[3]
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0

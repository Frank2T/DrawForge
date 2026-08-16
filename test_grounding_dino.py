"""
测试 Grounding DINO + MobileSAM 分割器
"""

import sys
import os
import numpy as np
import cv2
import time

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_segmenter(image_path: str):
    """测试分割器"""
    from src.grounding_dino_sam import GroundingDINOSegmenter

    print(f"\n{'='*60}")
    print("Grounding DINO + MobileSAM 测试")
    print(f"{'='*60}\n")

    # 加载图像
    print(f"1. 加载图像: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print("   ✗ 无法加载图像")
        return

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    print(f"   ✓ 尺寸: {image.shape[1]}x{image.shape[0]}\n")

    # 创建分割器
    print("2. 初始化分割器...")
    try:
        segmenter = GroundingDINOSegmenter(
            grounding_dino_checkpoint="models/groundingdino_swint_ogc.pth",
            mobile_sam_checkpoint="models/mobile_sam.pt",
            device="cuda",
            gpu_mem_limit=3 * 1024 * 1024 * 1024
        )
    except FileNotFoundError as e:
        print(f"   ✗ 模型文件不存在:")
        print(f"     {e}")
        print("\n   请运行: python download_models.py")
        return
    except Exception as e:
        print(f"   ✗ 初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # 测试 1: 默认提示
    print("\n" + "="*60)
    print("测试 1: 默认提示 (几何图元)")
    print("="*60)
    start_time = time.time()
    elements = segmenter.extract_elements(
        image_rgb,
        text_prompt="rectangle . triangle . diamond . arrow . box . shape . symbol . icon",
        box_threshold=0.30,
        text_threshold=0.25,
        min_area=100,
        max_boxes=50
    )
    test1_time = time.time() - start_time

    print(f"\n✓ 检测到 {len(elements)} 个元素")
    print(f"✓ 耗时: {test1_time*1000:.1f}ms")

    for i, elem in enumerate(elements[:5]):  # 只显示前5个
        print(f"\n  元素 {i}:")
        print(f"    标签: {elem['label']}")
        print(f"    置信度: {elem['confidence']:.3f}")
        print(f"    位置: {elem['bbox']}")
        print(f"    中心: {elem['center']}")

    # 测试 2: 电路图提示
    print("\n" + "="*60)
    print("测试 2: 电路图提示")
    print("="*60)
    start_time = time.time()
    elements_circuit = segmenter.extract_elements(
        image_rgb,
        text_prompt=segmenter.optimize_prompt_for_circuit(),
        box_threshold=0.25,
        text_threshold=0.20,
        min_area=50,
        max_boxes=100
    )
    test2_time = time.time() - start_time

    print(f"\n✓ 检测到 {len(elements_circuit)} 个元素")
    print(f"✓ 耗时: {test2_time*1000:.1f}ms")

    # 测试 3: 兼容旧接口
    print("\n" + "="*60)
    print("测试 3: 兼容旧版 SAM3 接口")
    print("="*60)
    start_time = time.time()
    elements_legacy = segmenter.extract_elements_legacy(
        image_rgb,
        min_area=100,
        max_boxes=50
    )
    test3_time = time.time() - start_time

    print(f"\n✓ 检测到 {len(elements_legacy)} 个元素")
    print(f"✓ 耗时: {test3_time*1000:.1f}ms")

    # 可视化结果（保存到文件）
    output_path = image_path.replace(".jpg", "_detections.jpg").replace(".png", "_detections.png")
    visualize_detections(image, elements, output_path)

    # 统计
    print("\n" + "="*60)
    print("测试统计")
    print("="*60)
    print(f"  测试 1 (默认提示): {test1_time*1000:.1f}ms, {len(elements)} 个元素")
    print(f"  测试 2 (电路图):   {test2_time*1000:.1f}ms, {len(elements_circuit)} 个元素")
    print(f"  测试 3 (旧接口):   {test3_time*1000:.1f}ms, {len(elements_legacy)} 个元素")
    print(f"\n  输出文件: {output_path}")
    print("="*60)


def visualize_detections(
    image: np.ndarray,
    elements: list,
    output_path: str,
    max_detections: int = 50
):
    """可视化检测结果"""
    import supervision as sv

    # 转换为 supervision 格式
    boxes = []
    labels = []
    scores = []

    for elem in elements[:max_detections]:
        x, y, w, h = elem['bbox']
        boxes.append([x, y, x + w, y + h])
        labels.append(elem['label'])
        scores.append(elem['confidence'])

    if not boxes:
        print("  ⚠ 没有检测结果可可视化")
        return

    # 创建标注
    detections = sv.Detections(
        xyxy=np.array(boxes),
        class_id=np.array([0] * len(boxes)),
        confidence=np.array(scores)
    )

    # 标注图像
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    annotated_image = box_annotator.annotate(
        scene=image.copy(),
        detections=detections
    )

    # 添加标签
    text_labels = [f"{label}: {score:.2f}" for label, score in zip(labels, scores)]
    annotated_image = label_annotator.annotate(
        scene=annotated_image,
        detections=detections,
        labels=text_labels
    )

    # 保存
    cv2.imwrite(output_path, annotated_image)
    print(f"  ✓ 可视化结果保存到: {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python test_grounding_dino.py <图片路径>")
        print("\n示例:")
        print("  python test_grounding_dino.py test_images/circuit.png")
        sys.exit(1)

    test_segmenter(sys.argv[1])

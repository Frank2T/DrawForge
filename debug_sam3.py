"""
调试 SAM3 分割问题
"""
import sys
import os
import numpy as np
import cv2

sys.path.insert(0, str(os.path.dirname(__file__)))

from src.sam3_segmenter import SAM3Segmenter


def debug_sam3(image_path: str):
    """调试 SAM3 分割"""
    print(f"\n{'='*60}")
    print("SAM3 调试模式")
    print(f"{'='*60}\n")

    # 加载图像
    print(f"1. 加载图像: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print("   ✗ 无法加载图像")
        return
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    print(f"   ✓ 尺寸: {image.shape[1]}x{image.shape[0]}")

    # 创建分割器
    print(f"\n2. 初始化 SAM3 分割器...")
    segmenter = SAM3Segmenter(
        vision_encoder_path=r"E:\DrawForge\models\vision_encoder_q4f16.onnx",
        mask_decoder_path=r"E:\DrawForge\models\prompt_encoder_mask_decoder_q4f16.onnx",
        device="cuda",
        input_size=1008
    )

    # 预处理
    print(f"\n3. 预处理图像...")
    tensor = segmenter.preprocess_image(image_rgb)
    print(f"   ✓ Tensor shape: {tensor.shape}")

    # 编码
    print(f"\n4. Vision Encoder 编码...")
    features = segmenter.encode_image(tensor)
    print(f"   ✓ 生成 {len(features)} 个特征层")
    for i, f in enumerate(features):
        print(f"     Feature {i}: shape={f.shape}")

    # 测试框提示分割
    print(f"\n5. 测试框提示分割...")

    # 找一个候选区域
    candidates = segmenter.find_candidate_regions(image, min_area=500)
    if not candidates:
        print("   ✗ 未找到候选区域")
        return

    # 取第一个候选框
    cand = candidates[0]
    x, y, w, h = cand['bbox']
    print(f"   测试框: [{x}, {y}, {x+w}, {y+h}]")

    # 缩放到模型尺寸
    h_img, w_img = image.shape[:2]
    scale_x = segmenter.input_size / w_img
    scale_y = segmenter.input_size / h_img

    # 正确格式: (1, 1, 4) -> [[x1, y1, x2, y2]]
    box = np.array([[
        [x * scale_x, y * scale_y],
        [(x + w) * scale_x, (y + h) * scale_y]
    ]], dtype=np.float32).reshape(1, 1, 4)

    print(f"   缩放后框 shape: {box.shape}")
    print(f"   缩放后框值: {box}")

    # 检查解码器输入
    print(f"\n6. 检查解码器输入...")
    feed = {
        "image_embeddings.0": features[0],
        "image_embeddings.1": features[1],
        "image_embeddings.2": features[2],
        "input_points": np.zeros((1, 1, 1, 2), dtype=np.float32),
        "input_labels": np.zeros((1, 1, 1), dtype=np.int64),
        "input_boxes": box,
    }

    print(f"   input_boxes shape: {feed['input_boxes'].shape}")
    print(f"   input_boxes dtype: {feed['input_boxes'].dtype}")
    print(f"   input_boxes 值:\n{feed['input_boxes']}")

    # 运行解码器
    print(f"\n7. 运行 Mask Decoder...")
    try:
        outputs = segmenter.decoder.run(None, feed)
        print(f"   ✓ 生成 {len(outputs)} 个输出")
        for i, out in enumerate(outputs):
            print(f"     Output {i}: shape={out.shape}, dtype={out.dtype}")
            if len(out.shape) > 0:
                print(f"              min={out.min():.6f}, max={out.max():.6f}, mean={out.mean():.6f}")

        # 检查 mask (outputs[1] 是 pred_masks)
        iou_scores = outputs[0]
        masks = outputs[1]
        object_scores = outputs[2]
        print(f"\n   IoU Scores: {iou_scores}")
        print(f"   Object Scores: {object_scores}")
        print(f"\n8. 检查分割结果...")
        print(f"   Masks shape: {masks.shape}")
        # masks shape: (batch_size, num_boxes, num_masks, H, W) = (1, 1, 3, 288, 288)

        h_img, w_img = image.shape[:2]

        # 遍历每个 box 的 masks
        for box_idx in range(masks.shape[1]):
            print(f"\n   Box {box_idx}:")
            for mask_idx in range(masks.shape[2]):
                mask = masks[0, box_idx, mask_idx]
                iou = iou_scores[0, box_idx, mask_idx]
                print(f"\n     Mask {mask_idx} (IoU={iou:.4f}):")
                print(f"       Shape: {mask.shape}")
                print(f"       值范围: [{mask.min():.6f}, {mask.max():.6f}]")

                # 阈值化
                binary_mask = mask > 0
                print(f"       非零像素: {binary_mask.sum()} / {binary_mask.size}")

                if binary_mask.sum() > 0:
                    coords = np.where(binary_mask)
                    y_min, y_max = coords[0].min(), coords[0].max()
                    x_min, x_max = coords[1].min(), coords[1].max()
                    print(f"       BBox (288x288空间): [{x_min}, {y_min}, {x_max-x_min}, {y_max-y_min}]")

                    # 转换回原图坐标
                    orig_x_min = int(x_min * (w_img / segmenter.input_size))
                    orig_x_max = int(x_max * (w_img / segmenter.input_size))
                    orig_y_min = int(y_min * (h_img / segmenter.input_size))
                    orig_y_max = int(y_max * (h_img / segmenter.input_size))
                    print(f"       BBox (原图空间):   [{orig_x_min}, {orig_y_min}, {orig_x_max-orig_x_min}, {orig_y_max-orig_y_min}]")

    except Exception as e:
        print(f"   ✗ 解码器运行失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python debug_sam3.py <图片路径>")
        sys.exit(1)

    debug_sam3(sys.argv[1])

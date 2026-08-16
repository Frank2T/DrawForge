"""
检查 SAM3 ONNX 模型的输入输出格式
"""
import onnxruntime as ort


def check_model(path: str, name: str):
    print(f"\n{'='*60}")
    print(f"{name}: {path}")
    print(f"{'='*60}")

    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])

    print(f"\n输入:")
    for inp in sess.get_inputs():
        print(f"  {inp.name}: shape={inp.shape}, dtype={inp.type}")

    print(f"\n输出:")
    for out in sess.get_outputs():
        print(f"  {out.name}: shape={out.shape}, dtype={out.type}")


if __name__ == "__main__":
    check_model(r"E:\DrawForge\models\vision_encoder_q4f16.onnx", "Vision Encoder")
    check_model(r"E:\DrawForge\models\prompt_encoder_mask_decoder_q4f16.onnx", "Mask Decoder")

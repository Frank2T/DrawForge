"""
配置管理模块
"""

import json
from pathlib import Path
from typing import Optional
from pydantic import BaseModel


class OpenAIConfig(BaseModel):
    """OpenAI API 配置"""
    api_base: str = "https://api.bytecatcode.org"
    api_key: str = ""
    model: str = "gpt-5.6-luna"
    max_tokens: int = 4096


class SAM3Config(BaseModel):
    """SAM3 模型配置（旧版 ONNX）"""
    vision_encoder: str = "models/vision_encoder_q4f16.onnx"
    mask_decoder: str = "models/prompt_encoder_mask_decoder_q4f16.onnx"
    input_size: int = 1008
    device: str = "cuda"


class GroundingDINOConfig(BaseModel):
    """Grounding DINO 配置"""
    model_checkpoint: str = "models/groundingdino_swint_ogc.pth"
    text_prompt: str = "rectangle . triangle . diamond . arrow . box . shape"
    box_threshold: float = 0.30
    text_threshold: float = 0.25
    device: str = "cuda"
    gpu_mem_limit: int = 3 * 1024 * 1024 * 1024  # 3GB显存限制


class MobileSAMConfig(BaseModel):
    """MobileSAM 配置"""
    model_path: str = "models/mobile_sam.pt"
    input_size: int = 1024
    device: str = "cuda"
    gpu_mem_limit: int = 3 * 1024 * 1024 * 1024  # 3GB显存限制


class OutputConfig(BaseModel):
    """输出配置"""
    format: str = "drawio"
    pretty_print: bool = True


class AppConfig(BaseModel):
    """应用配置"""
    openai: OpenAIConfig = OpenAIConfig()
    sam3: SAM3Config = SAM3Config()
    grounding_dino: GroundingDINOConfig = GroundingDINOConfig()
    mobile_sam: MobileSAMConfig = MobileSAMConfig()
    output: OutputConfig = OutputConfig()


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """加载配置文件"""
    if config_path is None:
        # 使用默认路径
        project_root = Path(__file__).parent.parent
        config_path = project_root / "configs" / "config.json"

    config_path = Path(config_path)

    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
        return AppConfig(**config_data)
    else:
        print(f"⚠ 配置文件不存在: {config_path}")
        print("使用默认配置")
        return AppConfig()


def save_config(config: AppConfig, config_path: str):
    """保存配置文件"""
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)

    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config.model_dump(), f, indent=2, ensure_ascii=False)

    print(f"✓ 配置已保存: {config_path}")

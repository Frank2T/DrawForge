"""
基础测试
"""

import pytest
from src.config import load_config, AppConfig


def test_config_load():
    """测试配置加载"""
    config = AppConfig()
    assert config.openai.model == "gpt-5.6-luna"
    assert config.sam3.device == "cuda"

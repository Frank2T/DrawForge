# DrawForge 🔥

将图片转换成可编辑的 DrawIO 图表

## 功能特点

- **SAM3 GPU 加速**：使用 ONNX Runtime + CUDA 13.3 进行高速图像分割
- **GPT Vision 理解**：通过 GPT-5.6-Luna 模型智能识别图表结构
- **DrawIO 生成**：输出标准 mxGraph XML，保持完全可编辑性
- **精确复刻**：保留文字、颜色、布局、连接关系

## 技术栈

- Python 3.10+
- ONNX Runtime 1.28.0 (GPU)
- SAM3 (Q4F16 量化版)
- OpenAI API (GPT Vision)
- DrawIO XML

## 安装

```bash
# 克隆仓库
git clone https://github.com/Frank2T/DrawForge.git
cd DrawForge

# 创建虚拟环境
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 安装依赖
pip install -r requirements.txt
```

## 配置

复制 `configs/config.example.json` 到 `configs/config.json` 并填入 API 密钥：

```json
{
  "openai": {
    "api_base": "https://api.bytecatcode.org",
    "api_key": "your-api-key",
    "model": "gpt-5.6-luna"
  }
}
```

## 使用

```bash
# 命令行模式
python -m src.main --image path/to/image.png --output output.drawio

# API 模式
python -m src.api
```

## 架构

```
图片 → SAM3 分割 → GPT Vision 理解 → DrawIO XML 生成
```

## License

MIT

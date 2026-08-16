# DrawForge 手动安装指南

## 问题

由于网络代理和 PyTorch 文件大小（2.8 GB），自动安装失败。请按以下步骤手动安装。

## 步骤 1: 安装 PyTorch

### 方法 A: 使用官方安装器（推荐）

```bash
# 访问 PyTorch 官网获取安装命令
# https://pytorch.org/get-started/locally/

# 选择:
# - PyTorch Build: Stable
# - Your OS: Windows
# - Package: Pip
# - Language: Python
# - Compute Platform: CUDA 11.8

# 复制生成的命令，例如:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 方法 B: 手动下载 whl 文件

```bash
# 1. 下载 PyTorch whl 文件（约 2.8 GB）
# https://download.pytorch.org/whl/cu118/torch/

# 2. 下载 torchvision
# https://download.pytorch.org/whl/cu118/torchvision/

# 3. 安装
pip install torch-2.7.1+cu118-cp313-cp313-win_amd64.whl
pip install torchvision-0.22.1+cu118-cp313-cp313-win_amd64.whl
```

### 方法 C: 使用 conda（如果安装了 Anaconda）

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```

## 步骤 2: 安装其他依赖

```bash
cd E:\DrawForge

# 激活虚拟环境（如果使用）
# C:\Users\frank\AppData\Local\hermes\hermes-agent\venv\Scripts\activate

# 安装依赖
python -m pip install groundingdino-py supervision requests tqdm pysocks
```

## 步骤 3: 下载模型

### Grounding DINO 模型

```bash
# 从 HuggingFace 下载
# 文件大小: ~700 MB
# URL: https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth

# 保存到: E:\DrawForge\models\groundingdino_swint_ogc.pth
```

**下载方法:**

1. **浏览器直接下载:**
   ```
   https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth
   ```
   保存到 `E:\DrawForge\models\groundingdino_swint_ogc.pth`

2. **使用 wget (如果安装了 Git Bash):**
   ```bash
   wget -P models/ https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth
   ```

3. **使用 curl:**
   ```bash
   curl -L -o models/groundingdino_swint_ogc.pth https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth
   ```

### MobileSAM 模型

```bash
# 从 GitHub 下载
# 文件大小: ~30 MB
# URL: https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt

# 保存到: E:\DrawForge\models\mobile_sam.pt
```

**下载方法:**

1. **浏览器直接下载:**
   ```
   https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt
   ```
   保存到 `E:\DrawForge\models\mobile_sam.pt`

2. **使用 wget:**
   ```bash
   wget -P models/ https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt
   ```

## 步骤 4: 验证安装

```bash
cd E:\DrawForge

# 测试 PyTorch
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

# 测试 Grounding DINO
python -c "from groundingdino.util.inference import load_model; print('✓ Grounding DINO OK')"

# 测试 MobileSAM
python -c "from mobile_sam import sam_model_registry; print('✓ MobileSAM OK')"

# 运行测试
python test_grounding_dino.py test_images/circuit.png
```

## 步骤 5: 运行完整流水线

```bash
cd E:\DrawForge

# 使用 Grounding DINO + MobileSAM
python -m src.main --image your_image.png --segmenter grounding_dino

# 自定义文本提示
python -m src.main --image circuit.png --segmenter grounding_dino \
  --text-prompt "resistor . capacitor . transistor"
```

## 常见问题

### Q1: 安装 groundingdino-py 失败

```bash
# 尝试从源码安装
git clone https://github.com/IDEA-Research/GroundingDINO.git
cd GroundingDINO
pip install -e .
```

### Q2: CUDA out of memory

```bash
# 降低显存限制，或使用 CPU
python -m src.main --image input.png --device cpu
```

### Q3: 模型下载慢

```bash
# 使用镜像或代理
# 或手动下载后放到 models/ 目录
```

### Q4: 导入错误

```bash
# 确保在项目根目录运行
cd E:\DrawForge
python -m src.main --image input.png
```

## 系统要求

- **Python**: 3.8+
- **PyTorch**: 2.0+ (CUDA 11.8)
- **GPU**: NVIDIA GPU with 6GB+ VRAM (RTX 3060 or better)
- **RAM**: 16GB+ recommended
- **磁盘**: 5GB+ for models and dependencies

## 验证清单

- [ ] PyTorch installed with CUDA support
- [ ] groundingdino-py installed
- [ ] supervision installed
- [ ] Grounding DINO model downloaded (~700 MB)
- [ ] MobileSAM model downloaded (~30 MB)
- [ ] Test script runs successfully

## 快速验证命令

```bash
cd E:\DrawForge

# 一键验证所有依赖
python -c "
import torch
import groundingdino
import mobile_sam
import supervision
import cv2
import numpy as np
print('✓ 所有依赖已安装')
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA: {torch.cuda.is_available()}')
print(f'  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"}')
"
```

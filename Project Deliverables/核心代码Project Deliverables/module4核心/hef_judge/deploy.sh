#!/bin/bash
# HEF-J 远程服务器部署脚本

set -e

echo "=========================================="
echo "HEF-J 部署脚本"
echo "=========================================="

# 1. 创建项目目录
mkdir -p ~/hef_judge
cd ~/hef_judge

# 2. 创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 3. 安装依赖
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers peft accelerate datasets vllm "ray[serve]" deepspeed mergekit fastapi uvicorn numpy pandas scikit-learn pyyaml tqdm

# 4. 检查 GPU
python3 -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')"

echo "部署完成!"

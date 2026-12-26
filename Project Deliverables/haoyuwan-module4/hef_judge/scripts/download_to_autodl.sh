#!/bin/bash
# 下载数据集和模型到 AutoDL 数据盘 (/root/autodl-tmp)
# 使用方法: bash scripts/download_to_autodl.sh

set -e

# 1. 设置环境变量 (使用数据盘缓存和国内镜像)
export HF_HOME="/root/autodl-tmp/hf_cache"
export HF_ENDPOINT="https://hf-mirror.com"
export DATA_DIR="/root/autodl-tmp/hef_data"
export MODEL_DIR="/root/autodl-tmp/models"

echo "=========================================="
echo "HEF-J 资源下载脚本 (AutoDL 优化)"
echo "------------------------------------------"
echo "缓存目录: $HF_HOME"
echo "数据目录: $DATA_DIR"
echo "模型目录: $MODEL_DIR"
echo "镜像站点: $HF_ENDPOINT"
echo "=========================================="

# 2. 创建目录
mkdir -p "$HF_HOME"
mkdir -p "$DATA_DIR"
mkdir -p "$MODEL_DIR"

# 3. 激活虚拟环境
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

# 安装 huggingface_hub 用于下载模型
pip install -U huggingface_hub -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 下载 Qwen 模型
echo ""
echo "[1/3] 下载模型 Qwen/Qwen3-8B..."
huggingface-cli download --resume-download Qwen/Qwen3-8B \
    --local-dir "$MODEL_DIR/Qwen3-8B" \
    --local-dir-use-symlinks False

echo ""
echo "[2/3] 下载并处理数据集..."
# 假如只想快速验证，可以取消下面这一行的注释
# ARGS="--max_samples 2000"
ARGS=""

python scripts/prepare_data.py \
    --output_dir "$DATA_DIR" \
    $ARGS

echo ""
echo "=========================================="
echo "✅ 所有资源准备完成!"
echo "模型路径: $MODEL_DIR/Qwen2.5-7B-Instruct"
echo "数据路径: $DATA_DIR"
echo "=========================================="
echo ""
echo "下一步操作:"
echo "1. 修改 configs/llama_factory/*.yaml 中的 model_name_or_path 为:"
echo "   $MODEL_DIR/Qwen2.5-7B-Instruct"
echo "2. 修改 configs/llama_factory/dataset_info.json 确保指向正确的数据文件"

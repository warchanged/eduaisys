# HEF-J 混合熵过滤裁判系统

基于 Qwen3-7B 的混合熵过滤裁判系统，融合 PPL/Entropy 不确定性过滤与 LLM-as-a-Judge 评估。

## 安装

```bash
pip install -r requirements.txt
```

## 项目结构

```
hef_judge/
├── configs/              # 配置文件
├── hef_judge/            # 核心代码
│   ├── scorer/           # 混合打分器
│   └── models/           # 模型定义
├── trainers/             # 训练器
├── distributed/          # Ray+vLLM 分布式
├── data/processors/      # 数据处理器
├── scripts/              # 脚本
└── tests/                # 测试
```

## 快速开始

```bash
# 1. 准备数据
python scripts/prepare_data.py

# 2. 训练 Judge 模型
python scripts/train_judge.py --config configs/llama_factory/judge_da_sft.yaml

# 3. 运行评估
python -m hef_judge.judge --input prompt.txt
```

## 硬件要求

- GPU: NVIDIA RTX PRO 6000 / 96GB (推荐)
- 显存: 最低 24GB (QLoRA), 96GB (Full Fine-tune + PPO)

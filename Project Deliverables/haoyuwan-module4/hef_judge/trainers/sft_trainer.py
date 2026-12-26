"""
SFT 训练器

封装 LLaMA-Factory SFT 训练流程。
"""

import os
from dataclasses import dataclass, field
from typing import Optional, List
from pathlib import Path


@dataclass
class SFTConfig:
    """SFT 训练配置"""
    # 模型
    model_name_or_path: str = "Qwen/Qwen3-7B"
    
    # 微调类型
    finetuning_type: str = "full"  # "full", "lora", "qlora"
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_target: str = "all"
    
    # 数据
    dataset: str = ""
    template: str = "qwen"
    cutoff_len: int = 8192
    
    # 训练
    per_device_train_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-5
    num_train_epochs: int = 3
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    
    # 精度
    bf16: bool = True
    flash_attn: str = "fa2"
    
    # 输出
    output_dir: str = "./outputs/sft"
    logging_steps: int = 10
    save_steps: int = 500
    
    # 评估
    eval_strategy: str = "steps"
    eval_steps: int = 500
    per_device_eval_batch_size: int = 16


class SFTTrainer:
    """
    SFT 训练器
    
    封装 LLaMA-Factory SFT 训练。
    """
    
    def __init__(self, config: SFTConfig):
        """
        初始化训练器
        
        Args:
            config: SFT 配置
        """
        self.config = config
    
    def _build_args(self) -> dict:
        """构建 LLaMA-Factory 参数"""
        args = {
            "model_name_or_path": self.config.model_name_or_path,
            "stage": "sft",
            "do_train": True,
            "finetuning_type": self.config.finetuning_type,
            "dataset": self.config.dataset,
            "template": self.config.template,
            "cutoff_len": self.config.cutoff_len,
            "per_device_train_batch_size": self.config.per_device_train_batch_size,
            "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
            "learning_rate": self.config.learning_rate,
            "num_train_epochs": self.config.num_train_epochs,
            "lr_scheduler_type": self.config.lr_scheduler_type,
            "warmup_ratio": self.config.warmup_ratio,
            "bf16": self.config.bf16,
            "flash_attn": self.config.flash_attn,
            "output_dir": self.config.output_dir,
            "logging_steps": self.config.logging_steps,
            "save_steps": self.config.save_steps,
            "eval_strategy": self.config.eval_strategy,
            "eval_steps": self.config.eval_steps,
        }
        
        if self.config.finetuning_type == "lora":
            args.update({
                "lora_rank": self.config.lora_rank,
                "lora_alpha": self.config.lora_alpha,
                "lora_target": self.config.lora_target,
            })
        
        return args
    
    def train(self):
        """执行训练"""
        try:
            from llamafactory.train import run_exp
        except ImportError:
            raise ImportError("请安装 LLaMA-Factory: pip install llamafactory")
        
        args = self._build_args()
        
        print(f"Starting SFT training...")
        print(f"  Model: {self.config.model_name_or_path}")
        print(f"  Dataset: {self.config.dataset}")
        print(f"  Output: {self.config.output_dir}")
        
        # 转换为命令行参数格式
        import sys
        sys.argv = ["llamafactory"]
        for k, v in args.items():
            if isinstance(v, bool):
                if v:
                    sys.argv.append(f"--{k}")
            else:
                sys.argv.extend([f"--{k}", str(v)])
        
        run_exp()
        
        print(f"Training completed! Model saved to: {self.config.output_dir}")
    
    def train_from_yaml(self, yaml_path: str):
        """
        从 YAML 配置文件训练
        
        Args:
            yaml_path: YAML 配置文件路径
        """
        import subprocess
        
        cmd = ["python", "-m", "llamafactory.train", yaml_path]
        print(f"Running: {' '.join(cmd)}")
        
        result = subprocess.run(cmd, check=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"Training failed!")
        
        print("Training completed!")

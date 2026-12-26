"""
DPO 训练器

封装 LLaMA-Factory DPO 训练流程。
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class DPOConfig:
    """DPO 训练配置"""
    # 模型
    model_name_or_path: str = ""
    
    # DPO 参数
    dpo_beta: float = 0.1
    dpo_loss: str = "sigmoid"  # "sigmoid", "hinge", "ipo", "kto"
    
    # 数据
    dataset: str = ""
    template: str = "qwen"
    cutoff_len: int = 4096
    
    # 训练
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-6
    num_train_epochs: int = 1
    
    # 输出
    output_dir: str = "./outputs/dpo"


class DPOTrainer:
    """
    DPO 训练器
    
    封装 LLaMA-Factory DPO 训练。
    """
    
    def __init__(self, config: DPOConfig):
        """
        初始化训练器
        
        Args:
            config: DPO 配置
        """
        self.config = config
    
    def _build_args(self) -> dict:
        """构建 LLaMA-Factory 参数"""
        return {
            "model_name_or_path": self.config.model_name_or_path,
            "stage": "dpo",
            "do_train": True,
            "finetuning_type": "full",
            "dpo_beta": self.config.dpo_beta,
            "dpo_loss": self.config.dpo_loss,
            "dataset": self.config.dataset,
            "template": self.config.template,
            "cutoff_len": self.config.cutoff_len,
            "per_device_train_batch_size": self.config.per_device_train_batch_size,
            "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
            "learning_rate": self.config.learning_rate,
            "num_train_epochs": self.config.num_train_epochs,
            "bf16": True,
            "flash_attn": "fa2",
            "output_dir": self.config.output_dir,
        }
    
    def train(self):
        """执行 DPO 训练"""
        try:
            from llamafactory.train import run_exp
        except ImportError:
            raise ImportError("请安装 LLaMA-Factory: pip install llamafactory")
        
        args = self._build_args()
        
        print(f"Starting DPO training...")
        print(f"  Model: {self.config.model_name_or_path}")
        print(f"  Beta: {self.config.dpo_beta}")
        print(f"  Output: {self.config.output_dir}")
        
        import sys
        sys.argv = ["llamafactory"]
        for k, v in args.items():
            if isinstance(v, bool):
                if v:
                    sys.argv.append(f"--{k}")
            else:
                sys.argv.extend([f"--{k}", str(v)])
        
        run_exp()
        
        print(f"DPO training completed!")
    
    def train_from_yaml(self, yaml_path: str):
        """从 YAML 配置文件训练"""
        import subprocess
        
        cmd = ["python", "-m", "llamafactory.train", yaml_path]
        print(f"Running: {' '.join(cmd)}")
        
        result = subprocess.run(cmd, check=True)
        print("DPO training completed!")

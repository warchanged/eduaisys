"""
训练脚本

使用 LLaMA-Factory 进行 Judge 模型训练。
"""

import os
import argparse
import subprocess
from pathlib import Path


def train_stage(config_path: str, stage_name: str):
    """执行单个训练阶段"""
    print(f"\n{'=' * 50}")
    print(f"Training Stage: {stage_name}")
    print(f"Config: {config_path}")
    print("=" * 50)
    
    # 检查 LLaMA-Factory 是否安装
    try:
        import llamafactory
        lf_path = Path(llamafactory.__file__).parent.parent
    except ImportError:
        print("LLaMA-Factory not found. Installing...")
        subprocess.run(["pip", "install", "llamafactory"], check=True)
        import llamafactory
        lf_path = Path(llamafactory.__file__).parent.parent
    
    # 运行训练
    cmd = [
        "python", "-m", "llamafactory.train",
        config_path
    ]
    
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(lf_path))
    
    if result.returncode != 0:
        raise RuntimeError(f"Training failed for {stage_name}")
    
    print(f"✓ {stage_name} completed successfully!")


def main():
    parser = argparse.ArgumentParser(description="训练 HEF-J Judge 模型")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="指定单个配置文件"
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=["da", "pr", "dpo", "all"],
        default="all",
        help="训练阶段: da (Direct Assessment), pr (Pairwise Ranking), dpo, all"
    )
    parser.add_argument(
        "--config_dir",
        type=str,
        default="./configs/llama_factory",
        help="配置文件目录"
    )
    args = parser.parse_args()
    
    config_dir = Path(args.config_dir)
    
    if args.config:
        # 单个配置文件
        train_stage(args.config, "Custom")
        return
    
    stages = {
        "da": (config_dir / "judge_da_sft.yaml", "Direct Assessment SFT"),
        "pr": (config_dir / "judge_pr_sft.yaml", "Pairwise Ranking SFT"),
        "dpo": (config_dir / "dpo_config.yaml", "DPO Safety Alignment")
    }
    
    if args.stage == "all":
        # 按顺序训练所有阶段
        for stage_key in ["da", "pr"]:
            config_path, stage_name = stages[stage_key]
            if config_path.exists():
                train_stage(str(config_path), stage_name)
        
        # 权重合并后再 DPO
        print("\n[注意] 请先运行 merge_weights.py 合并 DA 和 PR 模型")
        print("然后运行: python scripts/train_judge.py --stage dpo")
    else:
        config_path, stage_name = stages[args.stage]
        if not config_path.exists():
            print(f"Config not found: {config_path}")
            return
        train_stage(str(config_path), stage_name)


if __name__ == "__main__":
    main()

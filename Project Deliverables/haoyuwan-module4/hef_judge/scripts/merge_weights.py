"""
权重合并脚本

使用 DARE-Linear 方法合并 Direct Assessment 和 Pairwise Ranking 模型。
"""

import os
import argparse
import subprocess
from pathlib import Path


def merge_with_mergekit(
    model_a: str,
    model_b: str,
    output_dir: str,
    base_model: str = "Qwen/Qwen3-8B",
    method: str = "dare_linear"
):
    """使用 mergekit 进行权重合并"""
    
    print(f"\n{'=' * 50}")
    print("Weight Merging with DARE-Linear")
    print(f"Model A (DA): {model_a}")
    print(f"Model B (PR): {model_b}")
    print(f"Output: {output_dir}")
    print("=" * 50)
    
    # 创建临时配置文件
    config_content = f"""
models:
  - model: {model_a}
    parameters:
      weight: 0.5
      density: 0.5
  - model: {model_b}
    parameters:
      weight: 0.5
      density: 0.5
merge_method: {method}
base_model: {base_model}
parameters:
  normalize: true
dtype: bfloat16
"""
    
    config_path = Path(output_dir) / "merge_config.yaml"
    os.makedirs(output_dir, exist_ok=True)
    
    with open(config_path, 'w') as f:
        f.write(config_content)
    
    print(f"Merge config saved to: {config_path}")
    
    # 运行 mergekit
    cmd = [
        "mergekit-yaml",
        str(config_path),
        output_dir,
        "--cuda"
    ]
    
    print(f"Running: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True)
        print(f"\n✓ Merge completed! Output: {output_dir}")
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Merge failed: {e}")
        print("\n手动合并方法:")
        print("  1. pip install mergekit")
        print(f"  2. mergekit-yaml {config_path} {output_dir} --cuda")


def simple_merge(
    model_a_path: str,
    model_b_path: str,
    output_path: str,
    weight_a: float = 0.5
):
    """
    简单的线性权重合并
    
    当 mergekit 不可用时使用此方法。
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print("Using simple linear merge...")
    
    # 加载模型
    print(f"Loading model A from {model_a_path}...")
    model_a = AutoModelForCausalLM.from_pretrained(
        model_a_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu"
    )
    
    print(f"Loading model B from {model_b_path}...")
    model_b = AutoModelForCausalLM.from_pretrained(
        model_b_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu"
    )
    
    # 线性合并
    weight_b = 1.0 - weight_a
    print(f"Merging with weights: A={weight_a}, B={weight_b}")
    
    state_dict_a = model_a.state_dict()
    state_dict_b = model_b.state_dict()
    
    merged_state_dict = {}
    for key in state_dict_a.keys():
        merged_state_dict[key] = (
            weight_a * state_dict_a[key] + 
            weight_b * state_dict_b[key]
        )
    
    model_a.load_state_dict(merged_state_dict)
    
    # 保存
    print(f"Saving merged model to {output_path}...")
    model_a.save_pretrained(output_path)
    
    # 保存 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_a_path, trust_remote_code=True)
    tokenizer.save_pretrained(output_path)
    
    print(f"✓ Merge completed! Output: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="合并 DA 和 PR 模型权重")
    parser.add_argument(
        "--model_da",
        type=str,
        default="./outputs/judge_da",
        help="Direct Assessment 模型路径"
    )
    parser.add_argument(
        "--model_pr",
        type=str,
        default="./outputs/judge_pr",
        help="Pairwise Ranking 模型路径"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./outputs/judge_merged",
        help="输出路径"
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["dare_linear", "linear", "ties"],
        default="dare_linear",
        help="合并方法"
    )
    parser.add_argument(
        "--simple",
        action="store_true",
        help="使用简单线性合并 (不依赖 mergekit)"
    )
    args = parser.parse_args()
    
    # 检查模型是否存在
    if not Path(args.model_da).exists():
        print(f"Model A not found: {args.model_da}")
        print("请先运行 Direct Assessment SFT 训练")
        return
    
    if not Path(args.model_pr).exists():
        print(f"Model B not found: {args.model_pr}")
        print("请先运行 Pairwise Ranking SFT 训练")
        return
    
    if args.simple:
        simple_merge(args.model_da, args.model_pr, args.output)
    else:
        merge_with_mergekit(
            args.model_da,
            args.model_pr,
            args.output,
            method=args.method
        )


if __name__ == "__main__":
    main()

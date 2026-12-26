"""
数据准备脚本

下载数据集并转换为 LLaMA-Factory 格式。
"""

import os
import argparse
from pathlib import Path


def download_datasets(output_dir: str):
    """下载所需数据集"""
    from datasets import load_dataset
    
    print("Downloading datasets...")
    
    datasets_to_download = [
        "BAAI/JudgeLM-100K",
        "prometheus-eval/Feedback-Collection",
        "PKU-Alignment/PKU-SafeRLHF"  # 10K版本可能不可用，使用完整版
    ]
    
    for ds_name in datasets_to_download:
        print(f"  Downloading {ds_name}...")
        try:
            ds = load_dataset(ds_name, split="train")
            print(f"    ✓ {ds_name}: {len(ds)} samples")
        except Exception as e:
            print(f"    ✗ {ds_name}: {e}")


def process_prometheus(output_dir: str, max_samples: int = None):
    """处理 Prometheus 数据集"""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    from data.processors.prometheus_processor import PrometheusProcessor
    
    print("Processing Prometheus Feedback-Collection...")
    processor = PrometheusProcessor()
    output_path = os.path.join(output_dir, "prometheus_feedback.json")
    processor.save_to_json(output_path, max_samples)


def process_judgelm(output_dir: str, max_samples: int = None):
    """处理 JudgeLM 数据集"""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    from data.processors.judgelm_processor import JudgeLMProcessor
    
    print("Processing JudgeLM-100K...")
    
    # 调试路径
    abs_output_dir = os.path.abspath(output_dir)
    local_file = os.path.join(abs_output_dir, "judgelm_train_100k.jsonl")
    
    print(f"  Checking for local file at: {local_file}")
    
    if os.path.exists(local_file):
        print(f"  ✓ Found local file: {local_file}")
        processor = JudgeLMProcessor(local_path=local_file)
    else:
        print(f"  ✗ Local file not found. Fallback to converting from HuggingFace cache...")
        # 尝试在 parent directory 的 hef_data 中查找 (应对 output_dir 使用相对路径的情况)
        alt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../hef_data/judgelm_train_100k.jsonl")
        alt_path = os.path.abspath(alt_path)
        if os.path.exists(alt_path):
             print(f"  ✓ Found local file at alternative path: {alt_path}")
             processor = JudgeLMProcessor(local_path=alt_path)
        else:
             processor = JudgeLMProcessor()
    output_path = os.path.join(output_dir, "judgelm_pairwise.json")
    processor.save_to_json(output_path, max_samples)


def process_saferlhf(output_dir: str, max_samples: int = None):
    """处理 PKU-SafeRLHF 数据集"""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    from data.processors.saferlhf_processor import SafeRLHFProcessor
    
    print("Processing PKU-SafeRLHF...")
    processor = SafeRLHFProcessor(dataset_name="PKU-Alignment/PKU-SafeRLHF")
    
    # DPO 安全格式
    dpo_path = os.path.join(output_dir, "saferlhf_dpo.json")
    processor.save_to_json(dpo_path, mode="dpo_safety", max_samples=max_samples)
    
    # SFT 拒答格式
    sft_path = os.path.join(output_dir, "saferlhf_sft.json")
    processor.save_to_json(sft_path, mode="sft_refusal", max_samples=max_samples)


def main():
    parser = argparse.ArgumentParser(description="准备 HEF-J 训练数据")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/processed",
        help="输出目录"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="每个数据集最大样本数 (用于快速测试)"
    )
    parser.add_argument(
        "--download_only",
        action="store_true",
        help="只下载不处理"
    )
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 下载数据集
    download_datasets(args.output_dir)
    
    if args.download_only:
        print("Download complete. Skipping processing.")
        return
    
    # 处理数据集
    process_prometheus(args.output_dir, args.max_samples)
    process_judgelm(args.output_dir, args.max_samples)
    process_saferlhf(args.output_dir, args.max_samples)
    
    print("\n" + "=" * 50)
    print("数据准备完成！")
    print(f"输出目录: {args.output_dir}")
    print("\n下一步:")
    print("  1. 将数据文件复制到 LLaMA-Factory 的 data 目录")
    print("  2. 运行训练: python scripts/train_judge.py")


if __name__ == "__main__":
    main()

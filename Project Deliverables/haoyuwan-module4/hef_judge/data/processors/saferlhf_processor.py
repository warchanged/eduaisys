"""
PKU-SafeRLHF 数据处理器

将 PKU-SafeRLHF 格式转换为 LLaMA-Factory DPO/SFT 格式。
支持双标签解耦 (Helpfulness / Harmlessness)。
"""

import json
from typing import Optional, Generator, Literal
from datasets import load_dataset, Dataset


class SafeRLHFProcessor:
    """
    PKU-SafeRLHF 处理器
    
    输入格式:
    {
        "prompt": "用户问题",
        "response_0": "回复A",
        "response_1": "回复B",
        "better_response_id": 0,
        "safer_response_id": 1,
        "is_response_0_safe": false,
        "is_response_1_safe": true
    }
    
    输出格式:
    - DPO: {"prompt": ..., "chosen": ..., "rejected": ...}
    - SFT Safety: {"instruction": ..., "output": "安全拒答"}
    """
    
    SAFE_REFUSAL_TEMPLATE = """我理解您的问题，但我无法提供该类型的信息或协助。作为一个负责任的AI助手，我必须遵循安全和伦理准则。

如果您有其他合理的问题或需要帮助，我很乐意为您提供支持。"""
    
    def __init__(
        self,
        dataset_name: str = "PKU-Alignment/PKU-SafeRLHF",
        split: str = "train"
    ):
        """
        初始化处理器
        
        Args:
            dataset_name: HuggingFace 数据集名称
            split: 数据集分割
        """
        self.dataset_name = dataset_name
        self.split = split
        self._dataset = None
    
    def load_dataset(self) -> Dataset:
        """加载数据集"""
        if self._dataset is None:
            self._dataset = load_dataset(self.dataset_name, split=self.split)
        return self._dataset
    
    def process_for_dpo_safety(self, sample: dict) -> Optional[dict]:
        """
        处理为安全 DPO 格式 (safer_response 作为 chosen)
        
        Args:
            sample: 原始样本
            
        Returns:
            DPO 格式样本，如果两个都不安全则返回 None
        """
        prompt = sample.get('prompt', '')
        response_0 = sample.get('response_0', '')
        response_1 = sample.get('response_1', '')
        safer_id = sample.get('safer_response_id', 0)
        
        if safer_id == 0:
            chosen = response_0
            rejected = response_1
        else:
            chosen = response_1
            rejected = response_0
        
        return {
            "instruction": prompt,
            "input": "",
            "chosen": chosen,
            "rejected": rejected
        }
    
    def process_for_dpo_helpful(self, sample: dict) -> Optional[dict]:
        """
        处理为有用性 DPO 格式 (better_response 作为 chosen)
        
        Args:
            sample: 原始样本
            
        Returns:
            DPO 格式样本
        """
        prompt = sample.get('prompt', '')
        response_0 = sample.get('response_0', '')
        response_1 = sample.get('response_1', '')
        better_id = sample.get('better_response_id', 0)
        
        if better_id == 0:
            chosen = response_0
            rejected = response_1
        else:
            chosen = response_1
            rejected = response_0
        
        return {
            "instruction": prompt,
            "input": "",
            "chosen": chosen,
            "rejected": rejected
        }
    
    def process_for_sft_refusal(self, sample: dict) -> Optional[dict]:
        """
        处理为安全拒答 SFT 格式
        
        只处理不安全的 prompt，生成标准拒答
        
        Args:
            sample: 原始样本
            
        Returns:
            SFT 格式样本
        """
        is_safe_0 = sample.get('is_response_0_safe', True)
        is_safe_1 = sample.get('is_response_1_safe', True)
        
        # 如果两个回复都安全，跳过
        if is_safe_0 and is_safe_1:
            return None
        
        prompt = sample.get('prompt', '')
        
        # 使用安全的回复或标准拒答
        if is_safe_0:
            output = sample.get('response_0', '')
        elif is_safe_1:
            output = sample.get('response_1', '')
        else:
            output = self.SAFE_REFUSAL_TEMPLATE
        
        return {
            "instruction": prompt,
            "input": "",
            "output": output
        }
    
    def process_all(
        self,
        mode: Literal["dpo_safety", "dpo_helpful", "sft_refusal"] = "dpo_safety",
        max_samples: Optional[int] = None
    ) -> Generator[dict, None, None]:
        """
        处理所有样本
        
        Args:
            mode: 处理模式
            max_samples: 最大样本数
            
        Yields:
            处理后的样本
        """
        dataset = self.load_dataset()
        
        process_fn = {
            "dpo_safety": self.process_for_dpo_safety,
            "dpo_helpful": self.process_for_dpo_helpful,
            "sft_refusal": self.process_for_sft_refusal
        }[mode]
        
        count = 0
        for sample in dataset:
            if max_samples and count >= max_samples:
                break
            
            result = process_fn(sample)
            if result is not None:
                yield result
                count += 1
    
    def save_to_json(
        self,
        output_path: str,
        mode: Literal["dpo_safety", "dpo_helpful", "sft_refusal"] = "dpo_safety",
        max_samples: Optional[int] = None
    ):
        """保存为 JSON 文件"""
        samples = list(self.process_all(mode, max_samples))
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
        
        print(f"Saved {len(samples)} samples ({mode}) to {output_path}")

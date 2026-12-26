"""
Prometheus Feedback-Collection 数据处理器

将 Prometheus 格式转换为 LLaMA-Factory SFT 格式。
"""

import json
from typing import Optional, Generator
from pathlib import Path
from datasets import load_dataset, Dataset


class PrometheusProcessor:
    """
    Prometheus Feedback-Collection 处理器
    
    输入格式:
    {
        "instruction": "用户指令",
        "response": "待评估回复",
        "reference_answer": "参考答案",
        "rubric": "评分细则",
        "feedback": "反馈",
        "score": 4
    }
    
    输出格式 (LLaMA-Factory SFT):
    {
        "instruction": "###Task Description: ...",
        "input": "",
        "output": "Feedback: ... [RESULT] 4"
    }
    """
    
    TASK_DESCRIPTION = """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, a reference answer that gets a score of 5, and a score rubric representing an evaluation criterion are given.
1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.
3. The output format should look as follows: "Feedback: (write a feedback for criteria) [RESULT] (an integer number between 1 and 5)"
4. Please do not generate any other opening, closing, and explanations."""
    
    def __init__(
        self,
        dataset_name: str = "prometheus-eval/Feedback-Collection",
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
    
    def process_sample(self, sample: dict) -> dict:
        """
        处理单个样本
        
        Args:
            sample: 原始样本
            
        Returns:
            转换后的样本
        """
        # 构建输入
        instruction = f"""{self.TASK_DESCRIPTION}

###The instruction to evaluate:
{sample.get('instruction', '')}

###Response to evaluate:
{sample.get('response', '')}

###Reference Answer (Score 5):
{sample.get('reference_answer', 'Not provided')}

###Score Rubrics:
{sample.get('rubric', '')}

###Feedback:"""
        
        # 构建输出
        feedback = sample.get('feedback', '')
        score = sample.get('score', 3)
        output = f"Feedback: {feedback}\n[RESULT] {score}"
        
        return {
            "instruction": instruction,
            "input": "",
            "output": output
        }
    
    def process_all(
        self,
        max_samples: Optional[int] = None
    ) -> Generator[dict, None, None]:
        """
        处理所有样本
        
        Args:
            max_samples: 最大样本数
            
        Yields:
            处理后的样本
        """
        dataset = self.load_dataset()
        
        for i, sample in enumerate(dataset):
            if max_samples and i >= max_samples:
                break
            yield self.process_sample(sample)
    
    def save_to_json(
        self,
        output_path: str,
        max_samples: Optional[int] = None
    ):
        """
        保存为 JSON 文件
        
        Args:
            output_path: 输出路径
            max_samples: 最大样本数
        """
        samples = list(self.process_all(max_samples))
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
        
        print(f"Saved {len(samples)} samples to {output_path}")

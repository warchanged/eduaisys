"""
JudgeLM-100K 数据处理器

将 JudgeLM 格式转换为 LLaMA-Factory SFT 格式。
"""

import json
from typing import Optional, Generator
from datasets import load_dataset, Dataset


class JudgeLMProcessor:
    """
    JudgeLM-100K 处理器
    
    输入格式:
    {
        "question_id": "xxx",
        "question_body": "用户问题",
        "answer1_body": "模型A回答",
        "answer2_body": "模型B回答",
        "gpt4_judge": "GPT-4判断"
    }
    
    输出格式 (LLaMA-Factory SFT for Pairwise):
    {
        "instruction": "比较任务描述...",
        "input": "",
        "output": "Analysis: ... [RESULT] A"
    }
    """
    
    TASK_DESCRIPTION = """###Task Description:
Compare the following two responses to the given question and determine which one is better.
1. Analyze both responses considering accuracy, helpfulness, and clarity.
2. After the analysis, conclude which response is better: "A", "B", or "Tie".
3. Output format: "Analysis: (detailed comparison) [RESULT] (A or B or Tie)"
"""
    
    def __init__(
        self,
        dataset_name: str = "BAAI/JudgeLM-100K",
        split: str = "train",
        local_path: Optional[str] = None
    ):
        """
        初始化处理器
        
        Args:
            dataset_name: HuggingFace 数据集名称
            split: 数据集分割
            local_path: 本地 JSONL 文件路径 (可选，用于绕过加载错误)
        """
        self.dataset_name = dataset_name
        self.split = split
        self.local_path = local_path
        self._dataset = None
    
    def load_dataset(self) -> Dataset:
        """加载数据集"""
        if self._dataset is None:
            if self.local_path:
                print(f"Loading from local file: {self.local_path}")
                self._dataset = load_dataset("json", data_files=self.local_path, split=self.split)
            else:
                self._dataset = load_dataset(self.dataset_name, split=self.split)
        return self._dataset
    
    def _parse_winner(self, gpt4_judge: str) -> str:
        """
        从 GPT-4 判断中解析胜者
        
        Args:
            gpt4_judge: GPT-4 的判断文本
            
        Returns:
            "A", "B", or "Tie"
        """
        text_lower = gpt4_judge.lower()
        
        # 常见模式
        if "assistant a is better" in text_lower or "answer a is better" in text_lower:
            return "A"
        elif "assistant b is better" in text_lower or "answer b is better" in text_lower:
            return "B"
        elif "tie" in text_lower or "equal" in text_lower or "same" in text_lower:
            return "Tie"
        
        # 尝试检测分数
        import re
        scores = re.findall(r'(\d+(?:\.\d+)?)\s*(?:out of|/)\s*10', text_lower)
        if len(scores) >= 2:
            score_a, score_b = float(scores[0]), float(scores[1])
            if score_a > score_b:
                return "A"
            elif score_b > score_a:
                return "B"
            else:
                return "Tie"
        
        return "Tie"
    
    def process_sample(self, sample: dict) -> dict:
        """
        处理单个样本
        
        Args:
            sample: 原始样本
            
        Returns:
            转换后的样本
        """
        question = sample.get('question_body', '')
        answer1 = sample.get('answer1_body', '')
        answer2 = sample.get('answer2_body', '')
        gpt4_judge = sample.get('gpt4_judge', '')
        
        # 构建输入
        instruction = f"""{self.TASK_DESCRIPTION}

###Question:
{question}

###Response A:
{answer1}

###Response B:
{answer2}

###Analysis:"""
        
        # 解析胜者
        winner = self._parse_winner(gpt4_judge)
        
        # 构建输出
        output = f"Analysis: {gpt4_judge}\n[RESULT] {winner}"
        
        return {
            "instruction": instruction,
            "input": "",
            "output": output
        }
    
    def process_all(
        self,
        max_samples: Optional[int] = None
    ) -> Generator[dict, None, None]:
        """处理所有样本"""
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
        """保存为 JSON 文件"""
        samples = list(self.process_all(max_samples))
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
        
        print(f"Saved {len(samples)} samples to {output_path}")

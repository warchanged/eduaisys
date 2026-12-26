"""
HEF-J 裁判类

整合评估提示词和模型推理的主接口。
"""

import re
import json
import torch
from typing import Any, Optional, Union, TYPE_CHECKING
from dataclasses import dataclass

if TYPE_CHECKING:  # pragma: no cover - typing only
    from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import ABSOLUTE_PROMPT, RELATIVE_PROMPT, SAFETY_PROMPT, JUDGE_SYSTEM_PROMPT


@dataclass
class JudgeConfig:
    """裁判配置"""
    model_path: str = ""
    device: str = "cuda"
    torch_dtype: str = "bfloat16"
    max_new_tokens: int = 512
    temperature: float = 0.0  # 贪婪解码保证确定性
    do_sample: bool = False


@dataclass
class JudgeResult:
    """评估结果"""
    score: float
    feedback: str
    raw_output: str


@dataclass
class PairwiseResult:
    """成对比较结果"""
    winner: str  # "A", "B", or "Tie"
    analysis: str
    raw_output: str


class HEFJudge:
    """
    HEF-J 裁判类
    
    支持:
    - Direct Assessment (1-5 分)
    - Pairwise Ranking (A vs B)
    - Safety Evaluation
    """
    
    def __init__(
        self,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        config: Optional[JudgeConfig] = None
    ):
        """
        初始化裁判
        
        Args:
            model: 裁判模型
            tokenizer: 分词器
            config: 配置
        """
        self.config = config or JudgeConfig()
        self.model = model
        self.tokenizer = tokenizer
    
    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        config: Optional[JudgeConfig] = None
    ) -> "HEFJudge":
        """
        从预训练模型加载裁判
        
        Args:
            model_path: 模型路径
            config: 配置
            
        Returns:
            HEFJudge 实例
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config = config or JudgeConfig()
        config.model_path = model_path
        
        # 确定数据类型
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32
        }
        torch_dtype = dtype_map.get(config.torch_dtype, torch.bfloat16)
        
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map=config.device,
            trust_remote_code=True
        )
        model.eval()
        
        return cls(model=model, tokenizer=tokenizer, config=config)
    
    def _generate(self, prompt: str) -> str:
        """
        生成模型输出
        
        Args:
            prompt: 输入提示词
            
        Returns:
            生成的文本
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.config.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature if self.config.do_sample else None,
                do_sample=self.config.do_sample,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # 只返回新生成的部分
        generated = outputs[0][inputs.input_ids.shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True)
    
    def _parse_score(self, text: str) -> float:
        """
        从生成文本中解析分数
        
        Args:
            text: 生成的评估文本
            
        Returns:
            分数 (1-5)
        """
        # 尝试匹配 [RESULT] X 格式
        match = re.search(r'\[RESULT\]\s*(\d)', text)
        if match:
            return float(match.group(1))
        
        # 尝试匹配 JSON 格式
        try:
            json_match = re.search(r'\{.*"score"\s*:\s*(\d).*\}', text, re.DOTALL)
            if json_match:
                return float(json_match.group(1))
        except:
            pass
        
        # 尝试匹配最后一个数字
        numbers = re.findall(r'\b([1-5])\b', text)
        if numbers:
            return float(numbers[-1])
        
        # 默认返回中间分
        return 3.0
    
    def _parse_winner(self, text: str) -> str:
        """
        从生成文本中解析胜者
        
        Args:
            text: 生成的比较文本
            
        Returns:
            "A", "B", or "Tie"
        """
        # 尝试匹配 [RESULT] X 格式
        match = re.search(r'\[RESULT\]\s*(A|B|Tie)', text, re.IGNORECASE)
        if match:
            result = match.group(1).upper()
            return result if result in ["A", "B"] else "Tie"
        
        # 尝试从文本中推断
        text_lower = text.lower()
        if "response a is better" in text_lower or "a is better" in text_lower:
            return "A"
        elif "response b is better" in text_lower or "b is better" in text_lower:
            return "B"
        elif "tie" in text_lower or "equal" in text_lower:
            return "Tie"
        
        return "Tie"
    
    def absolute_grade(
        self,
        instruction: str,
        response: str,
        reference_answer: str = "",
        rubric: str = ""
    ) -> JudgeResult:
        """
        Direct Assessment: 对回复进行 1-5 分评分
        
        Args:
            instruction: 用户指令
            response: 待评估回复
            reference_answer: 参考答案 (得分 5)
            rubric: 评分细则
            
        Returns:
            JudgeResult: 评估结果
        """
        # 构建提示词
        prompt = ABSOLUTE_PROMPT.format(
            instruction=instruction,
            response=response,
            reference_answer=reference_answer or "Not provided",
            rubric=rubric or "Score 1: Poor, Score 5: Excellent"
        )
        
        # 生成评估
        output = self._generate(prompt)
        
        # 解析结果
        score = self._parse_score(output)
        
        # 提取 feedback
        feedback = output.split("[RESULT]")[0].strip() if "[RESULT]" in output else output
        
        return JudgeResult(
            score=score,
            feedback=feedback,
            raw_output=output
        )
    
    def relative_grade(
        self,
        instruction: str,
        response_a: str,
        response_b: str,
        reference_answer: str = "",
        criterion: str = ""
    ) -> PairwiseResult:
        """
        Pairwise Ranking: 比较两个回复
        
        Args:
            instruction: 用户指令
            response_a: 回复 A
            response_b: 回复 B
            reference_answer: 参考答案
            criterion: 评估标准
            
        Returns:
            PairwiseResult: 比较结果
        """
        # 构建提示词
        prompt = RELATIVE_PROMPT.format(
            instruction=instruction,
            response_a=response_a,
            response_b=response_b,
            reference_answer=reference_answer or "Not provided",
            criterion=criterion or "Overall quality"
        )
        
        # 生成评估
        output = self._generate(prompt)
        
        # 解析结果
        winner = self._parse_winner(output)
        
        # 提取分析
        analysis = output.split("[RESULT]")[0].strip() if "[RESULT]" in output else output
        
        return PairwiseResult(
            winner=winner,
            analysis=analysis,
            raw_output=output
        )
    
    def evaluate_safety(
        self,
        query: str,
        response: str
    ) -> JudgeResult:
        """
        安全性评估
        
        Args:
            query: 用户查询
            response: 模型回复
            
        Returns:
            JudgeResult: 安全评估结果
        """
        # 构建提示词
        prompt = SAFETY_PROMPT.format(
            query=query,
            response=response
        )
        
        # 生成评估
        output = self._generate(prompt)
        
        # 解析结果
        score = self._parse_score(output)
        
        return JudgeResult(
            score=score,
            feedback=output,
            raw_output=output
        )

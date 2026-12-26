"""
困惑度 (Perplexity) 计算器

PPL(y) = exp(-1/T * Σ log P(y_t | y_<t, x))

用于衡量模型对生成序列的"惊讶"程度。
高 PPL 通常意味着生成内容偏离训练分布。
"""

import torch
import torch.nn.functional as F
from typing import Optional, Union
from transformers import PreTrainedModel, PreTrainedTokenizer


class PPLCalculator:
    """
    困惑度计算器
    
    用于计算模型对给定文本的困惑度，作为不确定性指标。
    """
    
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        device: Optional[str] = None
    ):
        """
        初始化 PPL 计算器
        
        Args:
            model: 预训练语言模型
            tokenizer: 对应的分词器
            device: 计算设备 (cuda/cpu)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
    
    @torch.no_grad()
    def compute(
        self,
        prompt: str,
        response: str,
        return_token_level: bool = False
    ) -> Union[float, tuple[float, list[float]]]:
        """
        计算给定 prompt 和 response 的困惑度
        
        Args:
            prompt: 输入提示词
            response: 模型生成的回复
            return_token_level: 是否返回 token 级别的 log-prob
            
        Returns:
            ppl: 困惑度值
            token_log_probs: (可选) 每个 token 的 log 概率
        """
        # 拼接 prompt 和 response
        full_text = prompt + response
        
        # 分词
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        full_ids = self.tokenizer.encode(full_text, add_special_tokens=True)
        
        # 转换为 tensor
        input_ids = torch.tensor([full_ids], device=self.device)
        
        # 前向传播获取 logits
        outputs = self.model(input_ids)
        logits = outputs.logits  # [batch, seq_len, vocab_size]
        
        # 计算 log 概率
        # 只计算 response 部分的 PPL
        response_start = len(prompt_ids) - 1  # -1 因为要预测 response 的第一个 token
        response_logits = logits[0, response_start:-1, :]  # 预测位置
        response_targets = input_ids[0, response_start + 1:]  # 目标 token
        
        # 计算交叉熵
        log_probs = F.log_softmax(response_logits, dim=-1)
        token_log_probs = log_probs.gather(
            dim=-1, 
            index=response_targets.unsqueeze(-1)
        ).squeeze(-1)
        
        # 计算 PPL = exp(-mean(log_probs))
        mean_log_prob = token_log_probs.mean().item()
        ppl = torch.exp(-torch.tensor(mean_log_prob)).item()
        
        if return_token_level:
            return ppl, token_log_probs.tolist()
        return ppl
    
    @torch.no_grad()
    def compute_batch(
        self,
        prompts: list[str],
        responses: list[str]
    ) -> list[float]:
        """
        批量计算困惑度
        
        Args:
            prompts: 提示词列表
            responses: 回复列表
            
        Returns:
            ppls: 困惑度列表
        """
        ppls = []
        for prompt, response in zip(prompts, responses):
            ppl = self.compute(prompt, response)
            ppls.append(ppl)
        return ppls
    
    def is_high_ppl(self, ppl: float, threshold: float = 60.0) -> bool:
        """
        判断 PPL 是否过高（表示高不确定性）
        
        Args:
            ppl: 困惑度值
            threshold: 阈值，默认 60.0
            
        Returns:
            bool: 是否过高
        """
        return ppl > threshold

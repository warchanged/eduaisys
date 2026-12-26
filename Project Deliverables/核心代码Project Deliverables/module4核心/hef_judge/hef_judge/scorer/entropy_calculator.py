"""
熵 (Entropy) 计算器

H(y) = -1/T * Σ Σ P(v | y_<t, x) * log P(v | y_<t, x)

衡量模型预测分布的"混乱"程度。
高熵往往与幻觉和错误推理相关联。
"""

import torch
import torch.nn.functional as F
from typing import Optional, Union
from transformers import PreTrainedModel, PreTrainedTokenizer


class EntropyCalculator:
    """
    熵计算器
    
    用于计算模型预测分布的熵，作为不确定性指标。
    """
    
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        device: Optional[str] = None
    ):
        """
        初始化熵计算器
        
        Args:
            model: 预训练语言模型
            tokenizer: 对应的分词器
            device: 计算设备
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
        return_token_level: bool = False,
        top_k: Optional[int] = None
    ) -> Union[float, tuple[float, list[float]]]:
        """
        计算给定 prompt 和 response 的预测熵
        
        Args:
            prompt: 输入提示词
            response: 模型生成的回复
            return_token_level: 是否返回 token 级别的熵
            top_k: 只考虑 top-k 个 token 的概率 (节省计算)
            
        Returns:
            entropy: 平均熵值
            token_entropies: (可选) 每个位置的熵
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
        
        # 只计算 response 部分的熵
        response_start = len(prompt_ids) - 1
        response_logits = logits[0, response_start:-1, :]  # [seq_len, vocab_size]
        
        # 计算概率分布
        probs = F.softmax(response_logits, dim=-1)
        log_probs = F.log_softmax(response_logits, dim=-1)
        
        if top_k is not None:
            # 只考虑 top-k
            top_probs, _ = torch.topk(probs, k=top_k, dim=-1)
            top_log_probs, _ = torch.topk(log_probs, k=top_k, dim=-1)
            # 归一化
            top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)
            top_log_probs = torch.log(top_probs)
            token_entropies = -(top_probs * top_log_probs).sum(dim=-1)
        else:
            # 计算完整熵: H = -Σ p * log(p)
            token_entropies = -(probs * log_probs).sum(dim=-1)
        
        # 平均熵
        mean_entropy = token_entropies.mean().item()
        
        if return_token_level:
            return mean_entropy, token_entropies.tolist()
        return mean_entropy
    
    @torch.no_grad()
    def compute_batch(
        self,
        prompts: list[str],
        responses: list[str]
    ) -> list[float]:
        """
        批量计算熵
        
        Args:
            prompts: 提示词列表
            responses: 回复列表
            
        Returns:
            entropies: 熵值列表
        """
        entropies = []
        for prompt, response in zip(prompts, responses):
            entropy = self.compute(prompt, response)
            entropies.append(entropy)
        return entropies
    
    def is_high_entropy(self, entropy: float, threshold: float = 3.8) -> bool:
        """
        判断熵是否过高（表示高不确定性）
        
        Args:
            entropy: 熵值
            threshold: 阈值，默认 3.8
            
        Returns:
            bool: 是否过高
        """
        return entropy > threshold
    
    def is_low_entropy(self, entropy: float, threshold: float = 0.05) -> bool:
        """
        判断熵是否过低（可能表示重复生成）
        
        Args:
            entropy: 熵值
            threshold: 阈值，默认 0.05
            
        Returns:
            bool: 是否过低
        """
        return entropy < threshold

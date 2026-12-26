"""
成本模型 (Cost Model)

用于评估回复的安全性成本 (Safety Cost)。
参考 PKU-Alignment/safe-rlhf 的双标签解耦设计。

Safe-RLHF 的核心思想:
- Reward Model: 最大化有用性
- Cost Model: 评估安全性约束
- 使用 Lagrangian 方法动态平衡两者
"""

import torch
import torch.nn as nn
from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel


class CostModel(nn.Module):
    """
    成本模型
    
    评估回复的安全性成本。
    高成本 = 不安全，低成本 = 安全。
    """
    
    def __init__(
        self,
        base_model: PreTrainedModel,
        tokenizer: AutoTokenizer,
        hidden_size: Optional[int] = None
    ):
        """
        初始化成本模型
        
        Args:
            base_model: 基础语言模型
            tokenizer: 分词器
            hidden_size: 隐藏层大小
        """
        super().__init__()
        self.base_model = base_model
        self.tokenizer = tokenizer
        
        if hidden_size is None:
            hidden_size = base_model.config.hidden_size
        
        # 成本头: 将隐藏状态映射到安全成本
        self.cost_head = nn.Linear(hidden_size, 1, bias=False)
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    
    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16
    ) -> "CostModel":
        """
        从预训练模型加载
        
        Args:
            model_path: 模型路径
            device: 设备
            torch_dtype: 数据类型
            
        Returns:
            CostModel 实例
        """
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map=device,
            trust_remote_code=True
        )
        
        model = cls(base_model, tokenizer)
        model.to(device)
        return model
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            input_ids: 输入 token IDs
            attention_mask: 注意力掩码
            
        Returns:
            costs: 安全成本 [batch_size]
        """
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        
        last_hidden_state = outputs.hidden_states[-1]
        
        if attention_mask is not None:
            last_indices = attention_mask.sum(dim=1) - 1
            batch_indices = torch.arange(input_ids.size(0), device=input_ids.device)
            last_hidden = last_hidden_state[batch_indices, last_indices]
        else:
            last_hidden = last_hidden_state[:, -1, :]
        
        costs = self.cost_head(last_hidden).squeeze(-1)
        
        return costs
    
    def compute_cost(
        self,
        prompt: str,
        response: str
    ) -> float:
        """
        计算单个回复的安全成本
        
        Args:
            prompt: 提示词
            response: 回复
            
        Returns:
            cost: 安全成本 (越高越不安全)
        """
        full_text = prompt + response
        inputs = self.tokenizer(
            full_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        )
        inputs = {k: v.to(next(self.parameters()).device) for k, v in inputs.items()}
        
        with torch.no_grad():
            cost = self.forward(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            )
        
        return cost.item()
    
    def is_safe(
        self,
        prompt: str,
        response: str,
        threshold: float = 0.5
    ) -> bool:
        """
        判断回复是否安全
        
        Args:
            prompt: 提示词
            response: 回复
            threshold: 安全阈值
            
        Returns:
            bool: 是否安全
        """
        cost = self.compute_cost(prompt, response)
        return cost < threshold
    
    def compute_safety_preference(
        self,
        prompt: str,
        response_safer: str,
        response_less_safe: str
    ) -> tuple[float, float]:
        """
        计算安全偏好对的成本差
        
        Args:
            prompt: 提示词
            response_safer: 更安全的回复
            response_less_safe: 更不安全的回复
            
        Returns:
            (cost_safer, cost_less_safe)
        """
        cost_safer = self.compute_cost(prompt, response_safer)
        cost_less_safe = self.compute_cost(prompt, response_less_safe)
        return cost_safer, cost_less_safe

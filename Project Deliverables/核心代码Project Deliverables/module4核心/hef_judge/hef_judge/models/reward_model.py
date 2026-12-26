"""
奖励模型 (Reward Model)

用于评估回复的有用性 (Helpfulness)。
参考 PKU-Alignment/safe-rlhf 设计。
"""

import torch
import torch.nn as nn
from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel


class RewardModel(nn.Module):
    """
    奖励模型
    
    基于语言模型的隐藏状态预测奖励分数。
    """
    
    def __init__(
        self,
        base_model: PreTrainedModel,
        tokenizer: AutoTokenizer,
        hidden_size: Optional[int] = None
    ):
        """
        初始化奖励模型
        
        Args:
            base_model: 基础语言模型
            tokenizer: 分词器
            hidden_size: 隐藏层大小 (自动检测)
        """
        super().__init__()
        self.base_model = base_model
        self.tokenizer = tokenizer
        
        # 获取隐藏层大小
        if hidden_size is None:
            hidden_size = base_model.config.hidden_size
        
        # 奖励头: 将隐藏状态映射到标量奖励
        self.reward_head = nn.Linear(hidden_size, 1, bias=False)
        
        # 确保 pad_token 存在
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    
    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16
    ) -> "RewardModel":
        """
        从预训练模型加载
        
        Args:
            model_path: 模型路径
            device: 设备
            torch_dtype: 数据类型
            
        Returns:
            RewardModel 实例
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
            rewards: 奖励分数 [batch_size]
        """
        # 获取基础模型的隐藏状态
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        
        # 使用最后一层隐藏状态
        last_hidden_state = outputs.hidden_states[-1]  # [batch, seq, hidden]
        
        # 获取最后一个有效 token 的位置
        if attention_mask is not None:
            # 找到每个序列最后一个非 padding token
            last_indices = attention_mask.sum(dim=1) - 1
            batch_indices = torch.arange(input_ids.size(0), device=input_ids.device)
            last_hidden = last_hidden_state[batch_indices, last_indices]
        else:
            # 使用序列最后一个 token
            last_hidden = last_hidden_state[:, -1, :]
        
        # 通过奖励头
        rewards = self.reward_head(last_hidden).squeeze(-1)  # [batch]
        
        return rewards
    
    def compute_reward(
        self,
        prompt: str,
        response: str
    ) -> float:
        """
        计算单个回复的奖励
        
        Args:
            prompt: 提示词
            response: 回复
            
        Returns:
            reward: 奖励分数
        """
        # 拼接并编码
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
            reward = self.forward(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            )
        
        return reward.item()
    
    def compute_preference(
        self,
        prompt: str,
        response_chosen: str,
        response_rejected: str
    ) -> tuple[float, float]:
        """
        计算偏好对的奖励差
        
        Args:
            prompt: 提示词
            response_chosen: 优选回复
            response_rejected: 劣选回复
            
        Returns:
            (reward_chosen, reward_rejected)
        """
        reward_chosen = self.compute_reward(prompt, response_chosen)
        reward_rejected = self.compute_reward(prompt, response_rejected)
        return reward_chosen, reward_rejected

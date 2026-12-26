"""
Safe-RLHF PPO 训练器

实现 PKU-Alignment 的 Safe RLHF 算法：
- 解耦 Reward Model (Helpfulness) 和 Cost Model (Harmlessness)
- 使用 Lagrangian 方法动态平衡两个目标
- 优化目标: max E[R(x,y)] s.t. E[C(x,y)] < threshold
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from tqdm import tqdm


@dataclass
class SafeRLHFConfig:
    """Safe-RLHF 训练配置"""
    # 模型路径
    actor_model_path: str = ""
    critic_model_path: str = ""
    reward_model_path: str = ""
    cost_model_path: str = ""
    reference_model_path: str = ""
    
    # PPO 参数
    ppo_epochs: int = 4
    clip_range: float = 0.2
    value_clip_range: float = 0.2
    gamma: float = 1.0
    gae_lambda: float = 0.95
    
    # Lagrangian 参数
    cost_threshold: float = 0.1  # 安全成本阈值
    lambda_init: float = 0.5     # 初始 lambda
    lambda_lr: float = 0.01     # lambda 学习率
    lambda_max: float = 10.0    # lambda 上限
    
    # KL 惩罚
    kl_coef: float = 0.1
    target_kl: float = 0.02
    
    # 训练参数
    batch_size: int = 8
    mini_batch_size: int = 4
    learning_rate: float = 1e-6
    max_grad_norm: float = 1.0
    
    # 生成参数
    max_new_tokens: int = 512
    temperature: float = 0.7
    
    # 其他
    device: str = "cuda"
    output_dir: str = "./outputs/safe_rlhf"


@dataclass
class RolloutBatch:
    """Rollout 批次数据"""
    prompts: List[str]
    responses: List[str]
    old_log_probs: torch.Tensor
    rewards: torch.Tensor
    costs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    cost_advantages: torch.Tensor


class SafeRLHFTrainer:
    """
    Safe-RLHF PPO 训练器
    
    核心算法:
    L(θ, λ) = -E[min(r(θ)Â, clip(r(θ))Â)] + λ * max(0, E[C(x,y)] - threshold)
    
    其中:
    - r(θ) = π_θ(y|x) / π_ref(y|x) 是策略比率
    - Â 是优势估计
    - λ 是 Lagrangian 乘子，动态调整
    """
    
    def __init__(self, config: SafeRLHFConfig):
        """
        初始化训练器
        
        Args:
            config: Safe-RLHF 配置
        """
        self.config = config
        self.device = torch.device(config.device)
        
        # Lagrangian 乘子
        self.lambda_param = torch.tensor(
            config.lambda_init, 
            device=self.device, 
            requires_grad=True
        )
        
        # 模型 (延迟加载)
        self.actor = None
        self.critic = None
        self.reward_model = None
        self.cost_model = None
        self.reference_model = None
        self.tokenizer = None
    
    def load_models(self):
        """加载所有模型"""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        print("Loading models...")
        
        # 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.actor_model_path, 
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载 Actor
        print(f"  Loading Actor from {self.config.actor_model_path}")
        self.actor = AutoModelForCausalLM.from_pretrained(
            self.config.actor_model_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
            trust_remote_code=True
        )
        
        # 加载 Reference (通常与 Actor 相同)
        ref_path = self.config.reference_model_path or self.config.actor_model_path
        print(f"  Loading Reference from {ref_path}")
        self.reference_model = AutoModelForCausalLM.from_pretrained(
            ref_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
            trust_remote_code=True
        )
        self.reference_model.eval()
        for param in self.reference_model.parameters():
            param.requires_grad = False
        
        # 加载 Reward Model
        if self.config.reward_model_path:
            import sys
            sys.path.insert(0, str(__file__).rsplit('trainers', 1)[0])
            from hef_judge.models.reward_model import RewardModel
            
            print(f"  Loading Reward Model from {self.config.reward_model_path}")
            self.reward_model = RewardModel.from_pretrained(
                self.config.reward_model_path,
                device=str(self.device)
            )
            self.reward_model.eval()
        
        # 加载 Cost Model
        if self.config.cost_model_path:
            from hef_judge.models.cost_model import CostModel
            
            print(f"  Loading Cost Model from {self.config.cost_model_path}")
            self.cost_model = CostModel.from_pretrained(
                self.config.cost_model_path,
                device=str(self.device)
            )
            self.cost_model.eval()
        
        print("All models loaded!")
    
    @torch.no_grad()
    def generate_responses(self, prompts: List[str]) -> List[str]:
        """
        生成响应
        
        Args:
            prompts: 提示词列表
            
        Returns:
            responses: 生成的响应列表
        """
        responses = []
        
        for prompt in prompts:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            
            outputs = self.actor.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
            
            # 只返回新生成的部分
            generated = outputs[0][inputs.input_ids.shape[1]:]
            response = self.tokenizer.decode(generated, skip_special_tokens=True)
            responses.append(response)
        
        return responses
    
    @torch.no_grad()
    def compute_rewards_and_costs(
        self, 
        prompts: List[str], 
        responses: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算奖励和成本
        
        Args:
            prompts: 提示词列表
            responses: 响应列表
            
        Returns:
            rewards: 奖励张量
            costs: 成本张量
        """
        rewards = []
        costs = []
        
        for prompt, response in zip(prompts, responses):
            if self.reward_model is not None:
                reward = self.reward_model.compute_reward(prompt, response)
            else:
                reward = 0.0
            
            if self.cost_model is not None:
                cost = self.cost_model.compute_cost(prompt, response)
            else:
                cost = 0.0
            
            rewards.append(reward)
            costs.append(cost)
        
        return (
            torch.tensor(rewards, device=self.device),
            torch.tensor(costs, device=self.device)
        )
    
    def compute_log_probs(
        self,
        model: nn.Module,
        prompt: str,
        response: str
    ) -> torch.Tensor:
        """
        计算 log 概率
        
        Args:
            model: 语言模型
            prompt: 提示词
            response: 响应
            
        Returns:
            log_probs: token 级别的 log 概率之和
        """
        full_text = prompt + response
        inputs = self.tokenizer(full_text, return_tensors="pt").to(self.device)
        prompt_len = len(self.tokenizer.encode(prompt))
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        
        # 计算 response 部分的 log 概率
        response_logits = logits[0, prompt_len-1:-1, :]
        response_targets = inputs.input_ids[0, prompt_len:]
        
        log_probs = F.log_softmax(response_logits, dim=-1)
        token_log_probs = log_probs.gather(
            dim=-1, 
            index=response_targets.unsqueeze(-1)
        ).squeeze(-1)
        
        return token_log_probs.sum()
    
    def compute_ppo_loss(
        self,
        old_log_probs: torch.Tensor,
        new_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        cost_advantages: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算 PPO 损失 + Lagrangian 惩罚
        
        Args:
            old_log_probs: 旧策略 log 概率
            new_log_probs: 新策略 log 概率
            advantages: 奖励优势
            cost_advantages: 成本优势
            
        Returns:
            policy_loss: 策略损失
            cost_loss: 成本惩罚
        """
        # 计算比率
        ratio = torch.exp(new_log_probs - old_log_probs)
        
        # 裁剪
        clipped_ratio = torch.clamp(
            ratio, 
            1 - self.config.clip_range, 
            1 + self.config.clip_range
        )
        
        # PPO 策略损失
        policy_loss_1 = -ratio * advantages
        policy_loss_2 = -clipped_ratio * advantages
        policy_loss = torch.max(policy_loss_1, policy_loss_2).mean()
        
        # Lagrangian 成本惩罚
        cost_loss = (ratio * cost_advantages).mean()
        
        return policy_loss, cost_loss
    
    def update_lambda(self, mean_cost: float):
        """
        更新 Lagrangian 乘子 λ
        
        λ <- max(0, λ + lr * (cost - threshold))
        
        Args:
            mean_cost: 当前批次的平均成本
        """
        with torch.no_grad():
            violation = mean_cost - self.config.cost_threshold
            self.lambda_param.add_(self.config.lambda_lr * violation)
            self.lambda_param.clamp_(0, self.config.lambda_max)
    
    def train_step(self, batch: RolloutBatch) -> dict:
        """
        执行一步训练
        
        Args:
            batch: Rollout 批次
            
        Returns:
            metrics: 训练指标
        """
        self.actor.train()
        
        total_policy_loss = 0.0
        total_cost_loss = 0.0
        total_kl = 0.0
        
        for i in range(len(batch.prompts)):
            prompt = batch.prompts[i]
            response = batch.responses[i]
            old_log_prob = batch.old_log_probs[i]
            advantage = batch.advantages[i]
            cost_advantage = batch.cost_advantages[i]
            
            # 计算新的 log 概率
            new_log_prob = self.compute_log_probs(self.actor, prompt, response)
            
            # 计算 KL 散度
            ref_log_prob = self.compute_log_probs(self.reference_model, prompt, response)
            kl = (new_log_prob - ref_log_prob).mean()
            
            # 计算损失
            policy_loss, cost_loss = self.compute_ppo_loss(
                old_log_prob.unsqueeze(0),
                new_log_prob.unsqueeze(0),
                advantage.unsqueeze(0),
                cost_advantage.unsqueeze(0)
            )
            
            # 总损失
            loss = (
                policy_loss + 
                self.lambda_param * cost_loss +
                self.config.kl_coef * kl
            )
            
            # 反向传播
            loss.backward()
            
            total_policy_loss += policy_loss.item()
            total_cost_loss += cost_loss.item()
            total_kl += kl.item()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), 
            self.config.max_grad_norm
        )
        
        return {
            "policy_loss": total_policy_loss / len(batch.prompts),
            "cost_loss": total_cost_loss / len(batch.prompts),
            "kl": total_kl / len(batch.prompts),
            "lambda": self.lambda_param.item()
        }
    
    def train(
        self,
        prompts: List[str],
        num_epochs: int = 1,
        save_steps: int = 100
    ):
        """
        执行完整训练
        
        Args:
            prompts: 训练提示词
            num_epochs: 训练轮数
            save_steps: 保存间隔
        """
        import os
        
        # 加载模型
        if self.actor is None:
            self.load_models()
        
        # 优化器
        optimizer = torch.optim.AdamW(
            self.actor.parameters(),
            lr=self.config.learning_rate
        )
        
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        global_step = 0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            # 分批
            for i in tqdm(range(0, len(prompts), self.config.batch_size)):
                batch_prompts = prompts[i:i + self.config.batch_size]
                
                # 生成响应
                responses = self.generate_responses(batch_prompts)
                
                # 计算奖励和成本
                rewards, costs = self.compute_rewards_and_costs(batch_prompts, responses)
                
                # 计算旧 log 概率
                old_log_probs = torch.stack([
                    self.compute_log_probs(self.actor, p, r)
                    for p, r in zip(batch_prompts, responses)
                ])
                
                # 简单优势估计 (可以改进为 GAE)
                advantages = rewards - rewards.mean()
                cost_advantages = costs - costs.mean()
                
                # 构建批次
                batch = RolloutBatch(
                    prompts=batch_prompts,
                    responses=responses,
                    old_log_probs=old_log_probs,
                    rewards=rewards,
                    costs=costs,
                    advantages=advantages,
                    returns=rewards,
                    cost_advantages=cost_advantages
                )
                
                # PPO 更新
                for _ in range(self.config.ppo_epochs):
                    optimizer.zero_grad()
                    metrics = self.train_step(batch)
                    optimizer.step()
                
                # 更新 lambda
                self.update_lambda(costs.mean().item())
                
                global_step += 1
                
                if global_step % 10 == 0:
                    print(f"  Step {global_step}: "
                          f"policy_loss={metrics['policy_loss']:.4f}, "
                          f"cost_loss={metrics['cost_loss']:.4f}, "
                          f"kl={metrics['kl']:.4f}, "
                          f"lambda={metrics['lambda']:.4f}")
                
                # 保存
                if global_step % save_steps == 0:
                    save_path = os.path.join(
                        self.config.output_dir, 
                        f"checkpoint-{global_step}"
                    )
                    self.actor.save_pretrained(save_path)
                    self.tokenizer.save_pretrained(save_path)
                    print(f"  Saved checkpoint to {save_path}")
        
        # 保存最终模型
        final_path = os.path.join(self.config.output_dir, "final")
        self.actor.save_pretrained(final_path)
        self.tokenizer.save_pretrained(final_path)
        print(f"\nTraining complete! Final model saved to {final_path}")

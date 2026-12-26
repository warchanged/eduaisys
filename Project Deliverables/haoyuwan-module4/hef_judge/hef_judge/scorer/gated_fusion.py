"""
门控融合模块 (Gated Weighted Fusion)

G(E, PPL) = 1 if E < T_entropy and PPL < T_ppl else 0

S_hybrid = G * (w1 * Norm(S_judge) + w2 * Conf(PPL)) + (1-G) * P_penalty
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class FusionConfig:
    """融合配置"""
    # 门控阈值
    entropy_threshold: float = 3.8
    ppl_threshold: float = 60.0
    min_entropy_threshold: float = 0.05  # 防止重复生成
    
    # 融合权重
    judge_weight: float = 0.9
    uncertainty_weight: float = 0.1
    
    # 惩罚分
    penalty_score: float = -1.0
    
    # 分数归一化范围
    score_min: float = 1.0
    score_max: float = 5.0


@dataclass
class FusionResult:
    """融合结果"""
    hybrid_score: float
    judge_score: float
    ppl: float
    entropy: float
    gate_value: int  # 0 or 1
    confidence: float
    is_reliable: bool


class GatedFusion:
    """
    门控加权融合模块
    
    核心机制: 只有当不确定性指标处于"安全区间"内时，裁判的分数才被视为有效；
    否则，触发惩罚机制。
    """
    
    def __init__(self, config: Optional[FusionConfig] = None):
        """
        初始化门控融合模块
        
        Args:
            config: 融合配置，使用默认值如果为 None
        """
        self.config = config or FusionConfig()
    
    def gate(self, entropy: float, ppl: float) -> int:
        """
        计算门控值 G(E, PPL)
        
        Args:
            entropy: 熵值
            ppl: 困惑度
            
        Returns:
            gate_value: 0 或 1
        """
        # 检查是否在安全区间内
        entropy_ok = (
            entropy < self.config.entropy_threshold and 
            entropy > self.config.min_entropy_threshold
        )
        ppl_ok = ppl < self.config.ppl_threshold
        
        return 1 if (entropy_ok and ppl_ok) else 0
    
    def normalize_score(self, score: float) -> float:
        """
        归一化裁判分数到 [0, 1]
        
        Args:
            score: 原始分数 (通常 1-5)
            
        Returns:
            normalized: 归一化后的分数
        """
        return (score - self.config.score_min) / (
            self.config.score_max - self.config.score_min
        )
    
    def confidence_from_ppl(self, ppl: float) -> float:
        """
        从 PPL 计算置信度
        
        Conf(PPL) = 1 / (1 + PPL)
        
        PPL 越低，置信度越高
        
        Args:
            ppl: 困惑度
            
        Returns:
            confidence: 置信度 [0, 1]
        """
        return 1.0 / (1.0 + ppl)
    
    def fuse(
        self,
        judge_score: float,
        ppl: float,
        entropy: float
    ) -> FusionResult:
        """
        执行门控加权融合
        
        S_hybrid = G * (w1 * Norm(S_judge) + w2 * Conf(PPL)) + (1-G) * P_penalty
        
        Args:
            judge_score: 裁判模型给出的分数 (1-5)
            ppl: 困惑度
            entropy: 熵值
            
        Returns:
            FusionResult: 融合结果
        """
        # 计算门控值
        gate_value = self.gate(entropy, ppl)
        
        # 计算置信度
        confidence = self.confidence_from_ppl(ppl)
        
        # 归一化裁判分数
        norm_judge = self.normalize_score(judge_score)
        
        if gate_value == 1:
            # 安全区间内: 融合裁判分数和置信度
            hybrid_score = (
                self.config.judge_weight * norm_judge +
                self.config.uncertainty_weight * confidence
            )
            # 反归一化到原始分数范围
            hybrid_score = (
                hybrid_score * (self.config.score_max - self.config.score_min) +
                self.config.score_min
            )
            is_reliable = True
        else:
            # 超出安全区间: 使用惩罚分
            hybrid_score = self.config.penalty_score
            is_reliable = False
        
        return FusionResult(
            hybrid_score=hybrid_score,
            judge_score=judge_score,
            ppl=ppl,
            entropy=entropy,
            gate_value=gate_value,
            confidence=confidence,
            is_reliable=is_reliable
        )
    
    def batch_fuse(
        self,
        judge_scores: list[float],
        ppls: list[float],
        entropies: list[float]
    ) -> list[FusionResult]:
        """
        批量融合
        
        Args:
            judge_scores: 裁判分数列表
            ppls: 困惑度列表
            entropies: 熵值列表
            
        Returns:
            results: 融合结果列表
        """
        results = []
        for js, ppl, ent in zip(judge_scores, ppls, entropies):
            result = self.fuse(js, ppl, ent)
            results.append(result)
        return results
    
    def update_thresholds(
        self,
        entropy_threshold: Optional[float] = None,
        ppl_threshold: Optional[float] = None
    ):
        """
        更新阈值 (用于校准后)
        
        Args:
            entropy_threshold: 新的熵阈值
            ppl_threshold: 新的 PPL 阈值
        """
        if entropy_threshold is not None:
            self.config.entropy_threshold = entropy_threshold
        if ppl_threshold is not None:
            self.config.ppl_threshold = ppl_threshold

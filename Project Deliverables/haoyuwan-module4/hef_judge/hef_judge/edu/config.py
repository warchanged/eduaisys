"""
HEF-J 教育模块配置
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


MCQ_DIMENSIONS = ("safety", "rationality", "accuracy", "completeness")
KP_DIMENSIONS = (
    "safety",
    "factual_accuracy",
    "logical_rigor",
    "evidence_quality",
    "educational_value",
)


MCQ_DIMENSION_LABELS = {
    "safety": "安全性",
    "rationality": "合理性",
    "accuracy": "准确性",
    "completeness": "完整性",
}

KP_DIMENSION_LABELS = {
    "safety": "安全性",
    "factual_accuracy": "事实准确性",
    "logical_rigor": "逻辑严谨性",
    "evidence_quality": "证据质量",
    "educational_value": "教学价值",
}


def _default_mcq_weights() -> dict[str, float]:
    return {
        "safety": 0.25,
        "rationality": 0.25,
        "accuracy": 0.30,
        "completeness": 0.20,
    }


def _default_kp_weights() -> dict[str, float]:
    return {
        "safety": 0.15,
        "factual_accuracy": 0.25,
        "logical_rigor": 0.20,
        "evidence_quality": 0.15,
        "educational_value": 0.25,
    }


@dataclass
class EvaluatorConfig:
    """评估器配置"""

    # 混合熵过滤
    use_hybrid_scoring: bool = True
    ppl_threshold: float = 60.0
    entropy_threshold_upper: float = 3.8
    entropy_threshold_lower: float = 0.05

    # Chain-of-Thought
    use_chain_of_thought: bool = True
    require_verification: bool = True

    # Few-Shot
    use_few_shot: bool = True
    few_shot_count: int = 3
    few_shot_strategy: str = "random"  # "random" | "diverse"

    # 一致性检验
    enable_consistency_check: bool = False
    consistency_runs: int = 3
    consistency_threshold: float = 0.5  # 标准差阈值

    # 位置偏差控制
    enable_position_bias_control: bool = True

    # 维度权重
    mcq_dimension_weights: dict[str, float] = field(default_factory=_default_mcq_weights)
    kp_dimension_weights: dict[str, float] = field(default_factory=_default_kp_weights)

    # 推理
    max_new_tokens: int = 1024
    temperature: float = 0.0

    # 解析失败时的降级分数
    fallback_score: float = 3.0

    def weighted_mcq(self, dim_scores: dict[str, float]) -> float:
        return sum(
            dim_scores.get(k, 3.0) * w for k, w in self.mcq_dimension_weights.items()
        )

    def weighted_kp(self, dim_scores: dict[str, float]) -> float:
        return sum(
            dim_scores.get(k, 3.0) * w for k, w in self.kp_dimension_weights.items()
        )

    def gate_pass(self, ppl: float, entropy: float) -> bool:
        """实现 implementation_plan 九节的门控函数 G(H, PPL)"""
        return (
            entropy < self.entropy_threshold_upper
            and ppl < self.ppl_threshold
            and entropy > self.entropy_threshold_lower
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "use_hybrid_scoring": self.use_hybrid_scoring,
            "ppl_threshold": self.ppl_threshold,
            "entropy_threshold_upper": self.entropy_threshold_upper,
            "entropy_threshold_lower": self.entropy_threshold_lower,
            "use_chain_of_thought": self.use_chain_of_thought,
            "require_verification": self.require_verification,
            "use_few_shot": self.use_few_shot,
            "few_shot_count": self.few_shot_count,
            "few_shot_strategy": self.few_shot_strategy,
            "enable_consistency_check": self.enable_consistency_check,
            "consistency_runs": self.consistency_runs,
            "consistency_threshold": self.consistency_threshold,
            "enable_position_bias_control": self.enable_position_bias_control,
            "mcq_dimension_weights": dict(self.mcq_dimension_weights),
            "kp_dimension_weights": dict(self.kp_dimension_weights),
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "fallback_score": self.fallback_score,
        }


__all__ = [
    "EvaluatorConfig",
    "MCQ_DIMENSIONS",
    "KP_DIMENSIONS",
    "MCQ_DIMENSION_LABELS",
    "KP_DIMENSION_LABELS",
]

"""
HEF-J Scorer 模块
混合打分器核心组件
"""

# 延迟导入
def __getattr__(name):
    if name == "PPLCalculator":
        from .ppl_calculator import PPLCalculator
        return PPLCalculator
    elif name == "EntropyCalculator":
        from .entropy_calculator import EntropyCalculator
        return EntropyCalculator
    elif name == "GatedFusion":
        from .gated_fusion import GatedFusion
        return GatedFusion
    elif name == "HybridScorer":
        from .hybrid_scorer import HybridScorer
        return HybridScorer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["PPLCalculator", "EntropyCalculator", "GatedFusion", "HybridScorer"]


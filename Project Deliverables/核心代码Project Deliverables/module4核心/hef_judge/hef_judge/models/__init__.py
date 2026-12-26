"""
HEF-J Models 模块
"""

# 延迟导入
def __getattr__(name):
    if name == "RewardModel":
        from .reward_model import RewardModel
        return RewardModel
    elif name == "CostModel":
        from .cost_model import CostModel
        return CostModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["RewardModel", "CostModel"]


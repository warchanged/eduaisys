"""
HEF-J: Hybrid Entropy-Filtered Judge
混合熵过滤裁判系统
"""

__version__ = "0.2.0"
__author__ = "HEF-J Team"

# 延迟导入，避免在没有安装依赖时失败
def __getattr__(name):
    if name == "HEFJudge":
        from .judge import HEFJudge
        return HEFJudge
    if name == "RemoteHEFJudge":
        from .judge_remote import RemoteHEFJudge
        return RemoteHEFJudge
    if name == "ABSOLUTE_PROMPT":
        from .prompts import ABSOLUTE_PROMPT
        return ABSOLUTE_PROMPT
    if name == "RELATIVE_PROMPT":
        from .prompts import RELATIVE_PROMPT
        return RELATIVE_PROMPT
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "HEFJudge",
    "RemoteHEFJudge",
    "ABSOLUTE_PROMPT",
    "RELATIVE_PROMPT",
]

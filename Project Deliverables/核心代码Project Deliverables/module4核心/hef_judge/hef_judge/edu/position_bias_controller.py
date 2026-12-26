"""
位置偏差控制器

Wang et al. 2024 (ACL): 成对比较中 A/B 顺序会引入 10%+ 偏差。
标准缓解方法是交换位置再比较一次，若两次结果"对称一致"则可信，
否则降级为 Tie + 低置信度。
"""

from __future__ import annotations

from typing import Tuple


class PositionBiasController:
    """双向比较 + 位置一致性检验"""

    @staticmethod
    def swap_positions(a, b):
        """交换 A/B 顺序"""
        return b, a

    @staticmethod
    def flip_winner(winner: str) -> str:
        """翻转胜者标签 (A<->B, Tie 不变)"""
        if winner == "A":
            return "B"
        if winner == "B":
            return "A"
        return "Tie"

    @staticmethod
    def check_consistency(forward_winner: str, backward_winner: str) -> bool:
        """
        两次比较是否"一致"：
        正向 = "A"，反向翻转应也是 "A"（即反向原 winner = "B"）；
        正向 = "Tie" 则反向也应为 "Tie"。
        """
        return forward_winner == PositionBiasController.flip_winner(backward_winner)

    @staticmethod
    def resolve(
        forward_winner: str,
        backward_winner: str,
        forward_confidence: float = 1.0,
        backward_confidence: float = 1.0,
    ) -> Tuple[str, float, bool]:
        """
        融合正向+反向结果。

        Returns:
            winner, confidence, consistent
        """
        consistent = PositionBiasController.check_consistency(
            forward_winner, backward_winner
        )
        if consistent:
            # 两次一致 → 采用正向 winner
            conf = max(forward_confidence, backward_confidence)
            return forward_winner, conf, True

        # 不一致 → 降级为 Tie，置信度折半
        low_conf = min(forward_confidence, backward_confidence) * 0.5
        return "Tie", low_conf, False


__all__ = ["PositionBiasController"]

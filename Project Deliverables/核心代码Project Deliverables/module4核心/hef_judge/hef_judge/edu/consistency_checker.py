"""
评估一致性检验器

对同一输入多次评估，基于标准差判断是否可靠，并聚合维度分数。
"""

from __future__ import annotations

import math
from typing import Any, Union

from .models import DimensionScore, MCQEvalResult, KPEvalResult


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mu = _mean(xs)
    var = sum((x - mu) ** 2 for x in xs) / len(xs)
    return math.sqrt(var)


class ConsistencyChecker:
    """多次评估一致性检验"""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def check(self, scores: list[float]) -> dict[str, Any]:
        """检查分数一致性"""
        mean = _mean(scores)
        std = _std(scores)
        return {
            "mean": mean,
            "std": std,
            "is_consistent": std <= self.threshold,
            "scores": list(scores),
            # 0 std → 1.0 一致；std >= threshold → 0.0
            "consistency_score": max(0.0, min(1.0, 1.0 - std / max(self.threshold, 1e-6))),
        }

    def aggregate_dimension_scores(
        self, dim_lists: list[list[DimensionScore]]
    ) -> list[DimensionScore]:
        """跨多次评估聚合同名维度为均值"""
        if not dim_lists:
            return []

        by_name: dict[str, list[DimensionScore]] = {}
        for dims in dim_lists:
            for d in dims:
                by_name.setdefault(d.name, []).append(d)

        aggregated: list[DimensionScore] = []
        for name, items in by_name.items():
            avg = _mean([d.score for d in items])
            fb_parts = [d.feedback for d in items if d.feedback]
            aggregated.append(
                DimensionScore(name=name, score=avg, feedback=" | ".join(fb_parts))
            )
        return aggregated

    def aggregate(
        self,
        results: list[Union[MCQEvalResult, KPEvalResult]],
    ) -> dict[str, Any]:
        """聚合多次评估结果为均值 + 一致性元数据"""
        if not results:
            return {"overall_score": 0.0, "std": 0.0, "is_consistent": False}

        overalls = [r.overall_score for r in results]
        check = self.check(overalls)
        dims = self.aggregate_dimension_scores([r.dimensions for r in results])

        return {
            "overall_score": _mean(overalls),
            "std": check["std"],
            "is_consistent": check["is_consistent"],
            "consistency_score": check["consistency_score"],
            "dimensions": dims,
            "all_scores": overalls,
        }


__all__ = ["ConsistencyChecker"]

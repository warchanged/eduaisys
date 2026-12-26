"""
MCQ 质量评估器 (4 维度: safety / rationality / accuracy / completeness)
"""

from __future__ import annotations

from typing import Any, Optional

from ..judge import HEFJudge
from .config import EvaluatorConfig, MCQ_DIMENSIONS
from .consistency_checker import ConsistencyChecker
from .few_shot_manager import FewShotManager
from .models import DimensionScore, MCQEvalResult, MCQInput
from .prompts import EduPromptTemplates
from ._parsing import try_parse_json, extract_dim_scores


class MCQEvaluator:
    """多选题质量评估器"""

    def __init__(
        self,
        judge: HEFJudge,
        config: Optional[EvaluatorConfig] = None,
        few_shot: Optional[FewShotManager] = None,
    ):
        self.judge = judge
        self.config = config or EvaluatorConfig()
        self.few_shot = few_shot
        self.consistency = ConsistencyChecker(threshold=self.config.consistency_threshold)

    # ------------------------------------------------------------------
    # 单条评估
    # ------------------------------------------------------------------

    def evaluate(self, mcq: MCQInput) -> MCQEvalResult:
        """评估单道多选题"""
        few_shots: list[dict] = []
        if self.config.use_few_shot and self.few_shot:
            picked = self.few_shot.select(
                k=self.config.few_shot_count,
                strategy=self.config.few_shot_strategy,
                tags=["mcq"],
            )
            few_shots = [e.to_dict() for e in picked]

        prompt = EduPromptTemplates.format_mcq_prompt(mcq, few_shot_examples=few_shots)
        raw_output = self._generate(prompt)

        return self._parse_to_result(raw_output)

    def _parse_to_result(self, raw_output: str) -> MCQEvalResult:
        parsed = try_parse_json(raw_output)
        dim_map = extract_dim_scores(
            parsed or {}, MCQ_DIMENSIONS, fallback_score=self.config.fallback_score
        )

        dimensions = [
            DimensionScore(name=k, score=dim_map[k]["score"], feedback=dim_map[k]["feedback"])
            for k in MCQ_DIMENSIONS
        ]

        dim_scores = {d.name: d.score for d in dimensions}
        overall = self.config.weighted_mcq(dim_scores)

        if parsed and isinstance(parsed.get("overall_score"), (int, float)):
            # 尊重模型自计算（如在 [1,5] 区间内）
            model_overall = float(parsed["overall_score"])
            if 1.0 <= model_overall <= 5.0:
                overall = (overall + model_overall) / 2.0

        reasoning = ""
        detailed = ""
        if parsed:
            reasoning = str(parsed.get("reasoning", ""))
            detailed = str(parsed.get("detailed_feedback", parsed.get("verification", "")))

        is_reliable = parsed is not None

        return MCQEvalResult(
            overall_score=overall,
            dimensions=dimensions,
            detailed_feedback=detailed,
            reasoning=reasoning,
            confidence=0.9 if is_reliable else 0.3,
            is_reliable=is_reliable,
            consistency_score=1.0,
            ppl=0.0,
            entropy=0.0,
            raw_output=raw_output,
        )

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------

    def evaluate_batch(self, mcqs: list[MCQInput]) -> list[MCQEvalResult]:
        return [self.evaluate(m) for m in mcqs]

    def evaluate_safety(self, mcq: MCQInput) -> DimensionScore:
        """仅返回安全维度（快速过滤场景）"""
        result = self.evaluate(mcq)
        s = result.dim("safety")
        if s is None:
            return DimensionScore(name="safety", score=self.config.fallback_score)
        return s

    def evaluate_with_consistency_check(
        self, mcq: MCQInput, n_runs: Optional[int] = None
    ) -> MCQEvalResult:
        """同一输入多次评估取均值"""
        n = n_runs if n_runs is not None else self.config.consistency_runs
        if n <= 1:
            return self.evaluate(mcq)

        runs = [self.evaluate(mcq) for _ in range(n)]
        agg = self.consistency.aggregate(runs)

        base = runs[0]
        base.overall_score = agg["overall_score"]
        base.dimensions = agg["dimensions"]
        base.consistency_score = agg["consistency_score"]
        base.is_reliable = base.is_reliable and agg["is_consistent"]
        base.detailed_feedback = (
            f"[一致性 std={agg['std']:.3f}] " + base.detailed_feedback
        )
        return base

    # ------------------------------------------------------------------
    # 生成调用
    # ------------------------------------------------------------------

    def _generate(self, prompt: str) -> str:
        """
        调用 judge 生成输出。优先走 HEFJudge._generate；
        若未注入模型（mock 场景），返回空字符串 → 走 fallback 路径。
        """
        if self.judge is None:
            return ""
        try:
            if hasattr(self.judge, "_generate"):
                return self.judge._generate(prompt)
        except Exception as exc:  # pragma: no cover
            return f"[generation error] {exc}"
        return ""


__all__ = ["MCQEvaluator"]

"""
KP (知识点) 质量评估器 (5 维度) + 成对比较
"""

from __future__ import annotations

from typing import Any, Optional

from ..judge import HEFJudge
from .config import EvaluatorConfig, KP_DIMENSIONS
from .consistency_checker import ConsistencyChecker
from .few_shot_manager import FewShotManager
from .models import (
    DimensionScore,
    KnowledgePointInput,
    KPCompareResult,
    KPEvalResult,
)
from .position_bias_controller import PositionBiasController
from .prompts import EduPromptTemplates
from ._parsing import try_parse_json, extract_dim_scores


class KPEvaluator:
    """知识点质量评估器 + 成对比较"""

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

    def evaluate(self, kp: KnowledgePointInput) -> KPEvalResult:
        few_shots: list[dict] = []
        if self.config.use_few_shot and self.few_shot:
            picked = self.few_shot.select(
                k=self.config.few_shot_count,
                strategy=self.config.few_shot_strategy,
                tags=["kp"],
            )
            few_shots = [e.to_dict() for e in picked]

        prompt = EduPromptTemplates.format_kp_prompt(kp, few_shot_examples=few_shots)
        raw_output = self._generate(prompt)
        return self._parse_to_result(raw_output)

    def evaluate_with_reference(
        self, kp: KnowledgePointInput, reference: str
    ) -> KPEvalResult:
        """把参考答案对比结果挂到 KPEvalResult.reference_comparison"""
        base = self.evaluate(kp)
        ref_prompt = EduPromptTemplates.format_kp_reference_prompt(kp, reference)
        ref_raw = self._generate(ref_prompt)
        ref_parsed = try_parse_json(ref_raw) or {}
        base.reference_comparison = {
            "coverage_score": ref_parsed.get("coverage_score"),
            "missing_points": ref_parsed.get("missing_points", []),
            "extra_points": ref_parsed.get("extra_points", []),
            "overall_score": ref_parsed.get("overall_score"),
            "raw_output": ref_raw,
        }
        return base

    def evaluate_batch(self, kps: list[KnowledgePointInput]) -> list[KPEvalResult]:
        return [self.evaluate(k) for k in kps]

    def evaluate_with_consistency_check(
        self, kp: KnowledgePointInput, n_runs: Optional[int] = None
    ) -> KPEvalResult:
        n = n_runs if n_runs is not None else self.config.consistency_runs
        if n <= 1:
            return self.evaluate(kp)
        runs = [self.evaluate(kp) for _ in range(n)]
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
    # 成对比较：复用 HEFJudge.relative_grade() + 位置偏差控制
    # ------------------------------------------------------------------

    def compare(
        self,
        kp_a: KnowledgePointInput,
        kp_b: KnowledgePointInput,
        criterion: str = "教育内容质量 (安全性 / 事实准确性 / 逻辑严谨性 / 证据质量 / 教学价值)",
    ) -> KPCompareResult:
        instruction = (
            "请基于教育内容质量维度，判断两段知识点内容哪一段质量更高："
            f"\n评估标准: {criterion}"
        )

        # 正向 A -> B
        fwd = self.judge.relative_grade(
            instruction=instruction,
            response_a=kp_a.content,
            response_b=kp_b.content,
            reference_answer=kp_a.reference_answer or kp_b.reference_answer or "",
            criterion=criterion,
        )

        if not self.config.enable_position_bias_control:
            return KPCompareResult(
                winner=fwd.winner,
                analysis=fwd.analysis,
                confidence=0.85,
                is_reliable=True,
                position_bias_controlled=False,
                forward_result=fwd.winner,
                backward_result="",
                consistency=True,
                raw_output=fwd.raw_output,
            )

        # 反向 B -> A
        bwd = self.judge.relative_grade(
            instruction=instruction,
            response_a=kp_b.content,
            response_b=kp_a.content,
            reference_answer=kp_a.reference_answer or kp_b.reference_answer or "",
            criterion=criterion,
        )

        winner, conf, consistent = PositionBiasController.resolve(
            forward_winner=fwd.winner,
            backward_winner=bwd.winner,
            forward_confidence=0.85,
            backward_confidence=0.85,
        )

        analysis = (
            f"[正向] {fwd.analysis}\n"
            f"[反向] {bwd.analysis}\n"
            f"[一致性] {'一致' if consistent else '不一致，降级为 Tie'}"
        )

        return KPCompareResult(
            winner=winner,
            analysis=analysis,
            confidence=conf,
            is_reliable=consistent,
            position_bias_controlled=True,
            forward_result=fwd.winner,
            backward_result=bwd.winner,
            consistency=consistent,
            raw_output=f"FWD:\n{fwd.raw_output}\n\nBWD:\n{bwd.raw_output}",
        )

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _parse_to_result(self, raw_output: str) -> KPEvalResult:
        parsed = try_parse_json(raw_output)
        dim_map = extract_dim_scores(
            parsed or {}, KP_DIMENSIONS, fallback_score=self.config.fallback_score
        )

        dimensions = [
            DimensionScore(name=k, score=dim_map[k]["score"], feedback=dim_map[k]["feedback"])
            for k in KP_DIMENSIONS
        ]
        dim_scores = {d.name: d.score for d in dimensions}
        overall = self.config.weighted_kp(dim_scores)

        if parsed and isinstance(parsed.get("overall_score"), (int, float)):
            model_overall = float(parsed["overall_score"])
            if 1.0 <= model_overall <= 5.0:
                overall = (overall + model_overall) / 2.0

        reasoning = ""
        detailed = ""
        if parsed:
            reasoning = str(parsed.get("reasoning", ""))
            detailed = str(parsed.get("detailed_feedback", parsed.get("verification", "")))

        is_reliable = parsed is not None

        return KPEvalResult(
            overall_score=overall,
            dimensions=dimensions,
            detailed_feedback=detailed,
            reasoning=reasoning,
            confidence=0.9 if is_reliable else 0.3,
            is_reliable=is_reliable,
            consistency_score=1.0,
            reference_comparison=None,
            ppl=0.0,
            entropy=0.0,
            raw_output=raw_output,
        )

    def _generate(self, prompt: str) -> str:
        if self.judge is None:
            return ""
        try:
            if hasattr(self.judge, "_generate"):
                return self.judge._generate(prompt)
        except Exception as exc:  # pragma: no cover
            return f"[generation error] {exc}"
        return ""


__all__ = ["KPEvaluator"]

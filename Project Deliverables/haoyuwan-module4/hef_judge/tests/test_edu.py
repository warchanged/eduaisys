"""
HEF-J edu 模块单元测试 (18 个)

纯逻辑测试，不依赖真实模型：
- 为 HEFJudge._generate 提供可控 mock 返回
- 为 KPEvaluator.compare 注入桩 PairwiseResult
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from hef_judge.judge import HEFJudge, JudgeResult, PairwiseResult
from hef_judge.edu import (
    MCQInput,
    KnowledgePointInput,
    DimensionScore,
    MCQEvalResult,
    KPEvalResult,
    KPCompareResult,
    FewShotExample,
    EvaluatorConfig,
    EduPromptTemplates,
    PositionBiasController,
    ConsistencyChecker,
    FewShotManager,
    MCQEvaluator,
    KPEvaluator,
    MCQ_DIMENSIONS,
    KP_DIMENSIONS,
)
from hef_judge.edu._parsing import try_parse_json, extract_dim_scores


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_judge(raw_output: str) -> HEFJudge:
    """返回一个 `_generate` 被 mock 的 HEFJudge"""
    judge = HEFJudge(model=None, tokenizer=None)
    judge._generate = MagicMock(return_value=raw_output)
    return judge


MCQ_JSON_OUTPUT = json.dumps(
    {
        "reasoning": "CoT 分析……",
        "dimensions": [
            {"name": "safety", "score": 5, "feedback": "安全"},
            {"name": "rationality", "score": 4, "feedback": "干扰项合理"},
            {"name": "accuracy", "score": 5, "feedback": "事实正确"},
            {"name": "completeness", "score": 4, "feedback": "信息完整"},
        ],
        "overall_score": 4.6,
        "detailed_feedback": "高质量题目",
        "verification": "已复核",
    },
    ensure_ascii=False,
)


KP_JSON_OUTPUT = json.dumps(
    {
        "reasoning": "CoT 分析……",
        "dimensions": [
            {"name": "safety", "score": 5, "feedback": ""},
            {"name": "factual_accuracy", "score": 5, "feedback": ""},
            {"name": "logical_rigor", "score": 5, "feedback": ""},
            {"name": "evidence_quality", "score": 4, "feedback": ""},
            {"name": "educational_value", "score": 5, "feedback": ""},
        ],
        "overall_score": 4.8,
        "detailed_feedback": "OK",
    },
    ensure_ascii=False,
)


# ---------------------------------------------------------------------------
# 1) Data models
# ---------------------------------------------------------------------------

class TestMCQInput(unittest.TestCase):
    def test_valid_mcq_input(self):
        """T01: 构造合法 MCQInput + 选项归一化"""
        mcq = MCQInput(
            stem="九一八事变发生在哪一年？",
            options=["1931年", "1935年", "1937年", "1945年"],
            answer="A",
        )
        self.assertEqual(mcq.options_dict, {"A": "1931年", "B": "1935年", "C": "1937年", "D": "1945年"})
        self.assertIn("stem", mcq.to_dict())

    def test_empty_stem_raises(self):
        """T02: 空题干抛 ValueError"""
        with self.assertRaises(ValueError):
            MCQInput(stem="", options=["A", "B"], answer="A")

    def test_answer_not_in_options_raises(self):
        """T03: 答案不在选项中抛 ValueError"""
        with self.assertRaises(ValueError):
            MCQInput(
                stem="Q?",
                options={"A": "1", "B": "2"},
                answer="C",
            )


class TestKnowledgePointInput(unittest.TestCase):
    def test_kp_input_roundtrip(self):
        """T04: KnowledgePointInput to_dict/to_json 往返"""
        kp = KnowledgePointInput(content="1931年9月18日...", name="九一八事变")
        d = kp.to_dict()
        self.assertEqual(d["content"], "1931年9月18日...")
        # to_json 不抛错
        payload = kp.to_json()
        self.assertIn("九一八事变", payload)

    def test_empty_content_raises(self):
        """T05: 空内容抛 ValueError"""
        with self.assertRaises(ValueError):
            KnowledgePointInput(content="")


class TestDimensionResults(unittest.TestCase):
    def test_dimension_score_clamp(self):
        """T06: DimensionScore 超界会被夹紧到 [1,5]"""
        d = DimensionScore(name="safety", score=7.0)
        self.assertEqual(d.score, 5.0)
        d2 = DimensionScore(name="safety", score=-1.0)
        self.assertEqual(d2.score, 1.0)

    def test_mcq_eval_result_dim_lookup(self):
        """T07: MCQEvalResult.dim 能查到指定维度"""
        result = MCQEvalResult(
            overall_score=4.5,
            dimensions=[
                DimensionScore(name="safety", score=5),
                DimensionScore(name="accuracy", score=4),
            ],
        )
        self.assertIsNotNone(result.dim("safety"))
        self.assertIsNone(result.dim("nonexistent"))


# ---------------------------------------------------------------------------
# 2) Config
# ---------------------------------------------------------------------------

class TestEvaluatorConfig(unittest.TestCase):
    def test_default_weights_sum_to_one(self):
        """T08: MCQ/KP 默认权重之和为 1"""
        cfg = EvaluatorConfig()
        self.assertAlmostEqual(sum(cfg.mcq_dimension_weights.values()), 1.0, places=6)
        self.assertAlmostEqual(sum(cfg.kp_dimension_weights.values()), 1.0, places=6)

    def test_weighted_mcq_compute(self):
        """T09: EvaluatorConfig.weighted_mcq 按权重合成"""
        cfg = EvaluatorConfig()
        scores = {"safety": 5.0, "rationality": 5.0, "accuracy": 5.0, "completeness": 5.0}
        self.assertAlmostEqual(cfg.weighted_mcq(scores), 5.0, places=6)


# ---------------------------------------------------------------------------
# 3) Prompts
# ---------------------------------------------------------------------------

class TestPrompts(unittest.TestCase):
    def test_format_mcq_prompt_contains_stem(self):
        """T10: 格式化 MCQ prompt 应包含题干与选项"""
        mcq = MCQInput(
            stem="七七事变发生于哪一年？",
            options={"A": "1937年", "B": "1938年", "C": "1945年", "D": "1950年"},
            answer="A",
        )
        prompt = EduPromptTemplates.format_mcq_prompt(mcq)
        self.assertIn("七七事变", prompt)
        self.assertIn("A. 1937年", prompt)
        self.assertIn("safety", prompt)

    def test_format_kp_prompt_injects_few_shot(self):
        """T11: Few-Shot section 注入时，prompt 能包含示例 header"""
        kp = KnowledgePointInput(content="1842年签订《南京条约》……", grade_level="高中")
        few_shot = [
            {
                "input_data": {"content": "示例内容"},
                "expected_output": {"overall_score": 5.0},
                "explanation": "示例说明",
            }
        ]
        prompt = EduPromptTemplates.format_kp_prompt(kp, few_shot_examples=few_shot)
        self.assertIn("参考示例", prompt)
        self.assertIn("1842", prompt)


# ---------------------------------------------------------------------------
# 4) Parsing
# ---------------------------------------------------------------------------

class TestJsonParsing(unittest.TestCase):
    def test_try_parse_json_code_fence(self):
        """T12: 解析带 ```json 围栏的输出"""
        text = '前言...\n```json\n{"overall_score": 4.5, "winner": "A"}\n```\n后记'
        parsed = try_parse_json(text)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["winner"], "A")

    def test_extract_dim_scores_fallback(self):
        """T13: 解析失败时 fallback 分数 = 3"""
        dims = extract_dim_scores({}, MCQ_DIMENSIONS, fallback_score=3.0)
        self.assertEqual(len(dims), 4)
        self.assertEqual(dims["safety"]["score"], 3.0)


# ---------------------------------------------------------------------------
# 5) Helpers
# ---------------------------------------------------------------------------

class TestPositionBias(unittest.TestCase):
    def test_flip_and_consistency(self):
        """T14: PositionBiasController flip/consistency/resolve"""
        self.assertEqual(PositionBiasController.flip_winner("A"), "B")
        self.assertEqual(PositionBiasController.flip_winner("Tie"), "Tie")
        # forward=A, backward=B  → 一致 (翻转 B=A)
        self.assertTrue(PositionBiasController.check_consistency("A", "B"))
        # 不一致 → resolve 退到 Tie
        winner, conf, consistent = PositionBiasController.resolve("A", "A", 0.9, 0.9)
        self.assertEqual(winner, "Tie")
        self.assertFalse(consistent)


class TestConsistencyChecker(unittest.TestCase):
    def test_aggregate_mean_std(self):
        """T15: ConsistencyChecker.check 返回 mean/std/is_consistent"""
        checker = ConsistencyChecker(threshold=0.5)
        stats = checker.check([4.0, 4.0, 4.0])
        self.assertEqual(stats["mean"], 4.0)
        self.assertEqual(stats["std"], 0.0)
        self.assertTrue(stats["is_consistent"])

        stats_bad = checker.check([1.0, 5.0, 3.0])
        self.assertFalse(stats_bad["is_consistent"])


class TestFewShotManager(unittest.TestCase):
    def test_select_random_respects_k(self):
        """T16: FewShotManager 按 k 采样"""
        examples = [
            {"input_data": {"id": i}, "expected_output": {"score": i}, "tags": ["mcq"]}
            for i in range(5)
        ]
        mgr = FewShotManager(examples=examples, seed=42)
        picked = mgr.select(k=3, strategy="random")
        self.assertEqual(len(picked), 3)

        # diverse 策略
        diverse = mgr.select(k=2, strategy="diverse")
        self.assertEqual(len(diverse), 2)


# ---------------------------------------------------------------------------
# 6) Evaluators (w/ mocked judge)
# ---------------------------------------------------------------------------

class TestMCQEvaluator(unittest.TestCase):
    def test_evaluate_parses_4_dimensions(self):
        """T17: MCQEvaluator.evaluate 解析出 4 个维度 + reliable"""
        judge = _make_mock_judge(MCQ_JSON_OUTPUT)
        evaluator = MCQEvaluator(judge=judge, config=EvaluatorConfig(use_few_shot=False))
        mcq = MCQInput(
            stem="九一八事变发生在哪一年？",
            options=["1931年", "1935年", "1937年", "1945年"],
            answer="A",
            explanation="1931 年 9 月 18 日。",
        )
        result = evaluator.evaluate(mcq)
        self.assertIsInstance(result, MCQEvalResult)
        self.assertEqual(len(result.dimensions), 4)
        self.assertTrue(result.is_reliable)
        self.assertGreater(result.overall_score, 4.0)
        judge._generate.assert_called_once()

    def test_evaluate_fallback_on_garbage(self):
        """T18: 无法解析时返回 fallback 分数 + is_reliable=False"""
        judge = _make_mock_judge("完全不可解析的输出")
        evaluator = MCQEvaluator(judge=judge, config=EvaluatorConfig(use_few_shot=False))
        mcq = MCQInput(
            stem="Q?",
            options={"A": "x", "B": "y"},
            answer="A",
        )
        result = evaluator.evaluate(mcq)
        self.assertFalse(result.is_reliable)
        self.assertEqual(len(result.dimensions), 4)


class TestKPEvaluator(unittest.TestCase):
    def test_kp_evaluate_5_dimensions(self):
        """额外补充: KPEvaluator 解析 5 维度"""
        judge = _make_mock_judge(KP_JSON_OUTPUT)
        evaluator = KPEvaluator(judge=judge, config=EvaluatorConfig(use_few_shot=False))
        kp = KnowledgePointInput(content="1931年9月18日...", grade_level="初中")
        result = evaluator.evaluate(kp)
        self.assertEqual(len(result.dimensions), 5)
        self.assertTrue(result.is_reliable)

    def test_kp_compare_uses_relative_grade(self):
        """额外补充: compare() 调用 relative_grade 两次（正反）"""
        judge = HEFJudge(model=None, tokenizer=None)
        judge.relative_grade = MagicMock(
            side_effect=[
                PairwiseResult(winner="A", analysis="A better", raw_output="fwd"),
                # 反向 (B 放前面) → winner=B 表示 kp_a 依然胜
                PairwiseResult(winner="B", analysis="A still better", raw_output="bwd"),
            ]
        )
        evaluator = KPEvaluator(judge=judge, config=EvaluatorConfig(use_few_shot=False))
        a = KnowledgePointInput(content="详尽的 A 内容...")
        b = KnowledgePointInput(content="简短 B")
        cmp_result = evaluator.compare(a, b)
        self.assertIsInstance(cmp_result, KPCompareResult)
        self.assertEqual(cmp_result.winner, "A")
        self.assertTrue(cmp_result.consistency)
        self.assertEqual(judge.relative_grade.call_count, 2)


if __name__ == "__main__":
    unittest.main()

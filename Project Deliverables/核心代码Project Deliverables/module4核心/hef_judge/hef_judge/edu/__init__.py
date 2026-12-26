"""
HEF-J 教育 AI 整合模块

两个核心评估目标：
1. 教育内容质量（MCQ 4 维度 + KP 5 维度）
2. 教育内容成对比较（基于 HEFJudge.relative_grade + 位置偏差控制）

基座模型默认 Gemma 4 26B-A4B；也可通过 RemoteHEFJudge 走 OpenAI 兼容的托管 API。
"""

from .models import (
    MCQInput,
    KnowledgePointInput,
    DimensionScore,
    MCQEvalResult,
    KPEvalResult,
    KPCompareResult,
    FewShotExample,
)
from .config import (
    EvaluatorConfig,
    MCQ_DIMENSIONS,
    KP_DIMENSIONS,
    MCQ_DIMENSION_LABELS,
    KP_DIMENSION_LABELS,
)
from .prompts import (
    EduPromptTemplates,
    MCQ_EVAL_PROMPT,
    KP_EVAL_PROMPT,
    KP_COMPARE_PROMPT,
    KP_REFERENCE_PROMPT,
)
from .position_bias_controller import PositionBiasController
from .consistency_checker import ConsistencyChecker
from .few_shot_manager import FewShotManager
from .mcq_evaluator import MCQEvaluator
from .kp_evaluator import KPEvaluator

__all__ = [
    # Inputs / Results
    "MCQInput",
    "KnowledgePointInput",
    "DimensionScore",
    "MCQEvalResult",
    "KPEvalResult",
    "KPCompareResult",
    "FewShotExample",
    # Config
    "EvaluatorConfig",
    "MCQ_DIMENSIONS",
    "KP_DIMENSIONS",
    "MCQ_DIMENSION_LABELS",
    "KP_DIMENSION_LABELS",
    # Prompts
    "EduPromptTemplates",
    "MCQ_EVAL_PROMPT",
    "KP_EVAL_PROMPT",
    "KP_COMPARE_PROMPT",
    "KP_REFERENCE_PROMPT",
    # Helpers
    "PositionBiasController",
    "ConsistencyChecker",
    "FewShotManager",
    # Evaluators
    "MCQEvaluator",
    "KPEvaluator",
]

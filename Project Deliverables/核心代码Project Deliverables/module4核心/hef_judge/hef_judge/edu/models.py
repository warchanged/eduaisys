"""
HEF-J 教育模块数据模型

定义 MCQ/KP 评估所需的输入、维度分数、评估结果与成对比较结果等数据结构。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Optional, Union


# ---------------------------------------------------------------------------
# 输入结构
# ---------------------------------------------------------------------------

@dataclass
class MCQInput:
    """多选题输入"""

    stem: str
    options: Union[list[str], dict[str, str]]
    answer: Union[str, list[str]]
    explanation: str = ""
    knowledge_point: str = ""
    subject: str = "历史"
    grade: str = ""
    difficulty: str = ""

    def __post_init__(self) -> None:
        if not self.stem or not self.stem.strip():
            raise ValueError("MCQInput.stem 不能为空")

        opts = self._normalize_options()
        if len(opts) < 2:
            raise ValueError("MCQInput.options 至少需要 2 个")

        if isinstance(self.answer, list):
            answer_keys = self.answer
        else:
            answer_keys = [self.answer]

        for key in answer_keys:
            if key not in opts:
                raise ValueError(
                    f"MCQInput.answer={key!r} 不在选项键 {list(opts)} 中"
                )

    def _normalize_options(self) -> dict[str, str]:
        """把 list/dict 选项统一成 {label: text}"""
        if isinstance(self.options, dict):
            return dict(self.options)
        labels = ["A", "B", "C", "D", "E", "F"]
        return {labels[i]: text for i, text in enumerate(self.options)}

    @property
    def options_dict(self) -> dict[str, str]:
        return self._normalize_options()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["options"] = self.options_dict
        return data

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kw)


@dataclass
class KnowledgePointInput:
    """知识点输入"""

    content: str
    name: str = ""
    source_text: str = ""
    subject: str = "历史"
    grade_level: str = ""
    keywords: list[str] = field(default_factory=list)
    reference_answer: str = ""

    def __post_init__(self) -> None:
        if not self.content or not self.content.strip():
            raise ValueError("KnowledgePointInput.content 不能为空")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kw)


# ---------------------------------------------------------------------------
# 维度分数 & 评估结果
# ---------------------------------------------------------------------------

@dataclass
class DimensionScore:
    """单一维度评分"""

    name: str
    score: float
    feedback: str = ""

    def __post_init__(self) -> None:
        if not 1.0 <= float(self.score) <= 5.0:
            # 夹紧到合法区间，避免个别解析异常导致整个结果作废
            self.score = max(1.0, min(5.0, float(self.score)))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clamp(x: float, lo: float = 1.0, hi: float = 5.0) -> float:
    return max(lo, min(hi, float(x)))


@dataclass
class MCQEvalResult:
    """MCQ 评估结果 (4 维度)"""

    overall_score: float
    dimensions: list[DimensionScore]
    detailed_feedback: str = ""
    reasoning: str = ""
    confidence: float = 1.0
    is_reliable: bool = True
    consistency_score: float = 1.0
    ppl: float = 0.0
    entropy: float = 0.0
    raw_output: str = ""

    def __post_init__(self) -> None:
        self.overall_score = _clamp(self.overall_score)
        self.confidence = max(0.0, min(1.0, float(self.confidence)))
        self.consistency_score = max(0.0, min(1.0, float(self.consistency_score)))

    def dim(self, name: str) -> Optional[DimensionScore]:
        for d in self.dimensions:
            if d.name == name:
                return d
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_score": self.overall_score,
            "dimensions": [d.to_dict() for d in self.dimensions],
            "detailed_feedback": self.detailed_feedback,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "is_reliable": self.is_reliable,
            "consistency_score": self.consistency_score,
            "ppl": self.ppl,
            "entropy": self.entropy,
            "raw_output": self.raw_output,
        }

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kw)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCQEvalResult":
        dims = [DimensionScore(**d) for d in data.get("dimensions", [])]
        return cls(
            overall_score=data["overall_score"],
            dimensions=dims,
            detailed_feedback=data.get("detailed_feedback", ""),
            reasoning=data.get("reasoning", ""),
            confidence=data.get("confidence", 1.0),
            is_reliable=data.get("is_reliable", True),
            consistency_score=data.get("consistency_score", 1.0),
            ppl=data.get("ppl", 0.0),
            entropy=data.get("entropy", 0.0),
            raw_output=data.get("raw_output", ""),
        )


@dataclass
class KPEvalResult:
    """KP 评估结果 (5 维度)"""

    overall_score: float
    dimensions: list[DimensionScore]
    detailed_feedback: str = ""
    reasoning: str = ""
    confidence: float = 1.0
    is_reliable: bool = True
    consistency_score: float = 1.0
    reference_comparison: Optional[dict[str, Any]] = None
    ppl: float = 0.0
    entropy: float = 0.0
    raw_output: str = ""

    def __post_init__(self) -> None:
        self.overall_score = _clamp(self.overall_score)
        self.confidence = max(0.0, min(1.0, float(self.confidence)))
        self.consistency_score = max(0.0, min(1.0, float(self.consistency_score)))

    def dim(self, name: str) -> Optional[DimensionScore]:
        for d in self.dimensions:
            if d.name == name:
                return d
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_score": self.overall_score,
            "dimensions": [d.to_dict() for d in self.dimensions],
            "detailed_feedback": self.detailed_feedback,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "is_reliable": self.is_reliable,
            "consistency_score": self.consistency_score,
            "reference_comparison": self.reference_comparison,
            "ppl": self.ppl,
            "entropy": self.entropy,
            "raw_output": self.raw_output,
        }

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kw)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KPEvalResult":
        dims = [DimensionScore(**d) for d in data.get("dimensions", [])]
        return cls(
            overall_score=data["overall_score"],
            dimensions=dims,
            detailed_feedback=data.get("detailed_feedback", ""),
            reasoning=data.get("reasoning", ""),
            confidence=data.get("confidence", 1.0),
            is_reliable=data.get("is_reliable", True),
            consistency_score=data.get("consistency_score", 1.0),
            reference_comparison=data.get("reference_comparison"),
            ppl=data.get("ppl", 0.0),
            entropy=data.get("entropy", 0.0),
            raw_output=data.get("raw_output", ""),
        )


@dataclass
class KPCompareResult:
    """成对比较结果"""

    winner: str  # "A" | "B" | "Tie"
    analysis: str = ""
    confidence: float = 1.0
    is_reliable: bool = True
    position_bias_controlled: bool = True
    forward_result: str = ""
    backward_result: str = ""
    consistency: bool = True
    raw_output: str = ""

    def __post_init__(self) -> None:
        if self.winner not in {"A", "B", "Tie"}:
            self.winner = "Tie"
        self.confidence = max(0.0, min(1.0, float(self.confidence)))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kw)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KPCompareResult":
        return cls(**data)


# ---------------------------------------------------------------------------
# Few-Shot 示例
# ---------------------------------------------------------------------------

@dataclass
class FewShotExample:
    """Few-Shot 示例"""

    input_data: dict[str, Any]
    expected_output: dict[str, Any]
    explanation: str = ""
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "MCQInput",
    "KnowledgePointInput",
    "DimensionScore",
    "MCQEvalResult",
    "KPEvalResult",
    "KPCompareResult",
    "FewShotExample",
]

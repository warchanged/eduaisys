"""
/api/edu/* — 教育内容评估 API

三个端点委托给 hef_judge.edu 模块：
  - POST /api/edu/mcq      → MCQEvaluator.evaluate
  - POST /api/edu/kp       → KPEvaluator.evaluate
  - POST /api/edu/compare  → KPEvaluator.compare
  - GET  /api/edu/config   → 当前 EvaluatorConfig 元信息
  - GET  /api/edu/health   → 探活 + 裁判后端信息
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional, Union

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from hef_judge.edu import (
    EvaluatorConfig,
    KnowledgePointInput,
    KPEvaluator,
    MCQ_DIMENSION_LABELS,
    KP_DIMENSION_LABELS,
    MCQEvaluator,
    MCQInput,
)


router = APIRouter(prefix="/api/edu", tags=["edu"])


# ---------------------------------------------------------------------------
# 请求/响应模型
# ---------------------------------------------------------------------------

class MCQRequest(BaseModel):
    stem: str
    options: Union[list[str], dict[str, str]]
    answer: Union[str, list[str]]
    explanation: str = ""
    knowledge_point: str = ""
    subject: str = "历史"
    grade: str = ""
    difficulty: str = ""
    few_shot: bool = True


class KPRequest(BaseModel):
    content: str
    name: str = ""
    source_text: str = ""
    subject: str = "历史"
    grade_level: str = ""
    keywords: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    few_shot: bool = True


class KPComparePair(BaseModel):
    content: str
    name: str = ""


class KPCompareRequest(BaseModel):
    kp_a: KPComparePair
    kp_b: KPComparePair
    criterion: str = "教育内容质量 (安全性 / 事实准确性 / 逻辑严谨性 / 证据质量 / 教学价值)"


# ---------------------------------------------------------------------------
# 依赖注入（从 app.state 拿 evaluator 单例）
# ---------------------------------------------------------------------------

def _get_mcq(req: Request) -> MCQEvaluator:
    evaluator = getattr(req.app.state, "mcq_evaluator", None)
    if evaluator is None:
        raise HTTPException(
            status_code=503,
            detail="MCQ 评估器未初始化，请先在 .env 配置 JUDGE_API_KEY / NVIDIA_API_KEY",
        )
    return evaluator


def _get_kp(req: Request) -> KPEvaluator:
    evaluator = getattr(req.app.state, "kp_evaluator", None)
    if evaluator is None:
        raise HTTPException(
            status_code=503,
            detail="KP 评估器未初始化，请先在 .env 配置 JUDGE_API_KEY / NVIDIA_API_KEY",
        )
    return evaluator


async def _run_in_thread(fn, *args, **kwargs) -> Any:
    """裁判推理是 sync（HTTP 阻塞），放到线程池避免阻塞 event loop。"""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, lambda: fn(*args, **kwargs))


# ---------------------------------------------------------------------------
# 端点
# ---------------------------------------------------------------------------

@router.get("/config")
async def get_config(req: Request) -> dict[str, Any]:
    cfg: EvaluatorConfig = getattr(
        req.app.state, "edu_config", EvaluatorConfig()
    )
    return {
        "config": cfg.to_dict(),
        "mcq_dimensions": MCQ_DIMENSION_LABELS,
        "kp_dimensions": KP_DIMENSION_LABELS,
    }


@router.get("/health")
async def health(req: Request) -> dict[str, Any]:
    return {
        "ok": True,
        "mcq_ready": getattr(req.app.state, "mcq_evaluator", None) is not None,
        "kp_ready": getattr(req.app.state, "kp_evaluator", None) is not None,
        "judge_backend": getattr(req.app.state, "judge_backend", "unknown"),
        "judge_model": getattr(req.app.state, "judge_model", ""),
    }


@router.post("/mcq")
async def evaluate_mcq(req: Request, body: MCQRequest) -> dict[str, Any]:
    evaluator = _get_mcq(req)
    try:
        mcq = MCQInput(
            stem=body.stem,
            options=body.options,
            answer=body.answer,
            explanation=body.explanation,
            knowledge_point=body.knowledge_point,
            subject=body.subject,
            grade=body.grade,
            difficulty=body.difficulty,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    original_fs = evaluator.config.use_few_shot
    evaluator.config.use_few_shot = body.few_shot and evaluator.config.use_few_shot
    try:
        result = await _run_in_thread(evaluator.evaluate, mcq)
    except Exception as exc:  # pragma: no cover - 网络/模型失败
        raise HTTPException(status_code=502, detail=f"裁判调用失败: {exc}") from exc
    finally:
        evaluator.config.use_few_shot = original_fs

    return result.to_dict()


@router.post("/kp")
async def evaluate_kp(req: Request, body: KPRequest) -> dict[str, Any]:
    evaluator = _get_kp(req)
    try:
        kp = KnowledgePointInput(
            content=body.content,
            name=body.name,
            source_text=body.source_text,
            subject=body.subject,
            grade_level=body.grade_level,
            keywords=body.keywords,
            reference_answer=body.reference_answer,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    original_fs = evaluator.config.use_few_shot
    evaluator.config.use_few_shot = body.few_shot and evaluator.config.use_few_shot
    try:
        if body.reference_answer:
            result = await _run_in_thread(
                evaluator.evaluate_with_reference, kp, body.reference_answer
            )
        else:
            result = await _run_in_thread(evaluator.evaluate, kp)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=502, detail=f"裁判调用失败: {exc}") from exc
    finally:
        evaluator.config.use_few_shot = original_fs

    return result.to_dict()


@router.post("/compare")
async def compare_kp(req: Request, body: KPCompareRequest) -> dict[str, Any]:
    evaluator = _get_kp(req)
    try:
        a = KnowledgePointInput(content=body.kp_a.content, name=body.kp_a.name)
        b = KnowledgePointInput(content=body.kp_b.content, name=body.kp_b.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        result = await _run_in_thread(evaluator.compare, a, b, body.criterion)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=502, detail=f"裁判调用失败: {exc}") from exc

    return result.to_dict()


__all__ = ["router"]

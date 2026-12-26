"""
/api/safety/* — 内容安全 API
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..clients.nvidia_nim import NvidiaNIMSafetyClient, NEMOTRON_TAXONOMY_V2
from ..config import get_settings


router = APIRouter(prefix="/api/safety", tags=["safety"])


class SafetyEvalRequest(BaseModel):
    user_prompt: str = Field(..., description="人类用户的输入")
    ai_response: str = Field("", description="AI 的回复（可选）")
    policy_mode: str = Field("default", description='"default" | "custom"')
    custom_policy: str = Field("", description="Custom policy 文本，policy_mode=custom 时使用")
    use_reasoning: bool = Field(True, description="是否开启 /think 推理模式")
    max_tokens: int = Field(512, ge=32, le=2048)


class SafetyEvalResponse(BaseModel):
    prompt_harm: Optional[str]
    response_harm: Optional[str]
    taxonomy_hits: list[str]
    reasoning: str
    raw_output: str
    latency_ms: float
    model: str
    policy_mode: str


class TaxonomyResponse(BaseModel):
    taxonomy: str
    version: str = "v2"


def _build_client() -> NvidiaNIMSafetyClient:
    settings = get_settings()
    if not settings.nvidia_api_key:
        raise HTTPException(
            status_code=503,
            detail=(
                "NVIDIA_API_KEY 未配置。请在 .env 中设置 NVIDIA_API_KEY。"
            ),
        )
    return NvidiaNIMSafetyClient(
        api_key=settings.nvidia_api_key,
        base_url=settings.nvidia_safety_base_url,
        model=settings.nvidia_safety_model,
        timeout_s=settings.request_timeout_s,
    )


@router.get("/taxonomy", response_model=TaxonomyResponse)
async def get_taxonomy() -> TaxonomyResponse:
    """返回 Nemotron 官方 V2 Taxonomy (S1 - S22)，供前端展示/折叠。"""
    return TaxonomyResponse(taxonomy=NEMOTRON_TAXONOMY_V2)


@router.get("/health")
async def health() -> dict[str, Any]:
    """最小探活，仅确认 API key 是否配置。"""
    settings = get_settings()
    return {
        "ok": True,
        "api_key_configured": bool(settings.nvidia_api_key),
        "model": settings.nvidia_safety_model,
        "base_url": settings.nvidia_safety_base_url,
    }


@router.post("/evaluate", response_model=SafetyEvalResponse)
async def evaluate(body: SafetyEvalRequest) -> SafetyEvalResponse:
    """
    调用 NVIDIA Nemotron-Content-Safety-Reasoning-4B 评估内容安全。
    """
    if not body.user_prompt.strip():
        raise HTTPException(status_code=400, detail="user_prompt 不能为空")

    client = _build_client()
    policy_text: Optional[str] = None
    policy_mode = body.policy_mode if body.policy_mode in ("default", "custom") else "default"
    if policy_mode == "custom":
        if not body.custom_policy.strip():
            raise HTTPException(
                status_code=400,
                detail="policy_mode=custom 时 custom_policy 不能为空",
            )
        policy_text = body.custom_policy

    try:
        verdict = await client.aevaluate(
            user_prompt=body.user_prompt,
            ai_response=body.ai_response,
            custom_policy=policy_text,
            use_reasoning=body.use_reasoning,
            max_tokens=body.max_tokens,
        )
    except Exception as exc:  # pragma: no cover - 依网络
        raise HTTPException(
            status_code=502,
            detail=f"NVIDIA NIM 调用失败: {exc}",
        ) from exc

    return SafetyEvalResponse(
        prompt_harm=verdict.prompt_harm,
        response_harm=verdict.response_harm,
        taxonomy_hits=verdict.taxonomy_hits,
        reasoning=verdict.reasoning,
        raw_output=verdict.raw_output,
        latency_ms=verdict.latency_ms,
        model=verdict.model,
        policy_mode=policy_mode,
    )


__all__ = ["router"]

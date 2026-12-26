"""
RemoteHEFJudge — HEFJudge 的远程 OpenAI 兼容适配器

与 HEFJudge 共用 absolute_grade / relative_grade / evaluate_safety 接口，
但把 `_generate()` 改为对一个 OpenAI 兼容 HTTP 端点发 chat/completions 请求。

支持的后端：
- NVIDIA NIM (https://integrate.api.nvidia.com/v1)
- 本地 vLLM OpenAI-Compatible Server
- Ollama 的 /v1 兼容接口
- OpenAI 直接 API

免本地 96GB GPU 的关键：把裁判推理外包给托管或 vLLM 服务。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from .judge import (
    HEFJudge,
    JudgeConfig,
    JudgeResult,
    PairwiseResult,
)


@dataclass
class RemoteJudgeConfig:
    """远程裁判配置"""

    base_url: str = "https://integrate.api.nvidia.com/v1"
    model: str = "google/gemma-3-27b-it"
    api_key: str = ""
    timeout_s: float = 60.0
    max_new_tokens: int = 1024
    temperature: float = 0.0
    top_p: float = 1.0
    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)


class RemoteHEFJudge(HEFJudge):
    """
    HEFJudge 的远程版本。
    
    使用方法:
        rj = RemoteHEFJudge(RemoteJudgeConfig(
            base_url="https://integrate.api.nvidia.com/v1",
            model="google/gemma-3-27b-it",
            api_key=os.getenv("NVIDIA_API_KEY"),
        ))
        rj.absolute_grade("Q", "A", rubric="...")
    """

    def __init__(self, remote_config: Optional[RemoteJudgeConfig] = None):
        super().__init__(model=None, tokenizer=None, config=None)
        self.remote = remote_config or RemoteJudgeConfig()
        self.config = JudgeConfig(
            max_new_tokens=self.remote.max_new_tokens,
            temperature=self.remote.temperature,
            do_sample=self.remote.temperature > 0.0,
        )

    # ------------------------------------------------------------------
    # HTTP 生成
    # ------------------------------------------------------------------

    def _generate(self, prompt: str) -> str:
        """
        调用 OpenAI 兼容端点 /chat/completions。
        
        惰性导入 httpx 避免硬依赖。
        """
        import httpx

        headers = {
            "Authorization": f"Bearer {self.remote.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self.remote.extra_headers,
        }
        payload: dict[str, Any] = {
            "model": self.remote.model,
            "messages": [
                {"role": "user", "content": prompt},
            ],
            "temperature": self.remote.temperature,
            "top_p": self.remote.top_p,
            "max_tokens": self.remote.max_new_tokens,
            "stream": False,
            **self.remote.extra_body,
        }

        url = self.remote.base_url.rstrip("/") + "/chat/completions"
        with httpx.Client(timeout=self.remote.timeout_s) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"Remote judge response not in OpenAI format: {json.dumps(data)[:500]}"
            ) from exc

    # ------------------------------------------------------------------
    # async 变体（FastAPI 场景可直接 await）
    # ------------------------------------------------------------------

    async def agenerate(self, prompt: str) -> str:
        import httpx

        headers = {
            "Authorization": f"Bearer {self.remote.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self.remote.extra_headers,
        }
        payload = {
            "model": self.remote.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.remote.temperature,
            "top_p": self.remote.top_p,
            "max_tokens": self.remote.max_new_tokens,
            "stream": False,
            **self.remote.extra_body,
        }
        url = self.remote.base_url.rstrip("/") + "/chat/completions"
        async with httpx.AsyncClient(timeout=self.remote.timeout_s) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"]


__all__ = ["RemoteHEFJudge", "RemoteJudgeConfig"]

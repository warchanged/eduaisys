"""
HEF-J backend 运行时配置

通过环境变量驱动，启动时加载 .env（可选）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


def _env(name: str, default: str = "") -> str:
    val = os.getenv(name, "")
    return val if val else default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "")
    if not raw:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "")
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "")
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass
class BackendSettings:
    """Backend 全局配置（单例）"""

    # -- NVIDIA NIM 安全模型 --
    nvidia_api_key: str = field(default_factory=lambda: _env("NVIDIA_API_KEY"))
    nvidia_safety_base_url: str = field(
        default_factory=lambda: _env(
            "NVIDIA_SAFETY_BASE_URL", "https://integrate.api.nvidia.com/v1"
        )
    )
    nvidia_safety_model: str = field(
        default_factory=lambda: _env(
            "NVIDIA_SAFETY_MODEL", "nvidia/nemotron-content-safety-reasoning-4b"
        )
    )
    safety_default_reasoning: bool = field(
        default_factory=lambda: _env_bool("SAFETY_DEFAULT_REASONING", True)
    )

    # -- 教育评估裁判 --
    judge_backend: str = field(default_factory=lambda: _env("JUDGE_BACKEND", "remote"))
    judge_base_url: str = field(
        default_factory=lambda: _env(
            "JUDGE_BASE_URL", "https://integrate.api.nvidia.com/v1"
        )
    )
    judge_model: str = field(
        default_factory=lambda: _env("JUDGE_MODEL", "google/gemma-3-27b-it")
    )
    judge_api_key: str = field(default_factory=lambda: _env("JUDGE_API_KEY"))
    judge_local_model_path: str = field(
        default_factory=lambda: _env("JUDGE_LOCAL_MODEL_PATH", "")
    )

    # -- 通用 --
    request_timeout_s: float = field(
        default_factory=lambda: _env_float("REQUEST_TIMEOUT_S", 60.0)
    )
    max_new_tokens: int = field(
        default_factory=lambda: _env_int("MAX_NEW_TOKENS", 1024)
    )
    enable_cors: bool = field(default_factory=lambda: _env_bool("ENABLE_CORS", True))

    def fallback_judge_api_key(self) -> str:
        return self.judge_api_key or self.nvidia_api_key


_settings: Optional[BackendSettings] = None


def get_settings() -> BackendSettings:
    global _settings
    if _settings is None:
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        _settings = BackendSettings()
    return _settings


__all__ = ["BackendSettings", "get_settings"]

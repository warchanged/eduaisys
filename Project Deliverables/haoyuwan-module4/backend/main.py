"""
HEF-J v2 FastAPI 应用入口

- /api/safety/*    NVIDIA Nemotron Content-Safety
- /api/edu/*       教育内容评估（MCQ / KP / 成对比较）
- /                静态 UI (998/ui)
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))
_HEFJUDGE_ROOT = _PKG_ROOT / "hef_judge"
if str(_HEFJUDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_HEFJUDGE_ROOT))

from backend.config import get_settings  # noqa: E402
from backend.routers import edu as edu_router  # noqa: E402
from backend.routers import safety as safety_router  # noqa: E402
from hef_judge.edu import (  # noqa: E402
    EvaluatorConfig,
    FewShotManager,
    KPEvaluator,
    MCQEvaluator,
)

logger = logging.getLogger("hefj.backend")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


UI_DIR = _PKG_ROOT / "ui"
EXAMPLES_DIR = _HEFJUDGE_ROOT / "hef_judge" / "edu" / "examples"


def _load_judge(settings):
    """按配置构造 HEFJudge（远程 OpenAI 兼容 or 本地 Transformers）。"""
    backend = settings.judge_backend.lower()

    if backend == "remote":
        api_key = settings.fallback_judge_api_key()
        if not api_key:
            logger.warning(
                "JUDGE_BACKEND=remote 但未设置 JUDGE_API_KEY/NVIDIA_API_KEY，edu 端点将返回 503"
            )
            return None
        from hef_judge.judge_remote import RemoteHEFJudge, RemoteJudgeConfig

        judge = RemoteHEFJudge(
            RemoteJudgeConfig(
                base_url=settings.judge_base_url,
                model=settings.judge_model,
                api_key=api_key,
                timeout_s=settings.request_timeout_s,
                max_new_tokens=settings.max_new_tokens,
            )
        )
        logger.info(
            "Loaded RemoteHEFJudge base=%s model=%s",
            settings.judge_base_url,
            settings.judge_model,
        )
        return judge

    if backend == "local":
        if not settings.judge_local_model_path:
            logger.warning(
                "JUDGE_BACKEND=local 但 JUDGE_LOCAL_MODEL_PATH 未设置，edu 端点将返回 503"
            )
            return None
        from hef_judge.judge import HEFJudge, JudgeConfig

        cfg = JudgeConfig(
            max_new_tokens=settings.max_new_tokens,
            temperature=0.0,
        )
        try:
            judge = HEFJudge.from_pretrained(settings.judge_local_model_path, cfg)
        except Exception as exc:  # pragma: no cover
            logger.error("Local judge 加载失败: %s", exc)
            return None
        logger.info("Loaded local HEFJudge from %s", settings.judge_local_model_path)
        return judge

    logger.warning("JUDGE_BACKEND=%s 未知（使用 'remote' 或 'local'）", backend)
    return None


def _load_few_shot(filename: str) -> Optional[FewShotManager]:
    path = EXAMPLES_DIR / filename
    try:
        return FewShotManager.from_json_file(path)
    except Exception as exc:
        logger.warning("加载 few-shot 示例失败 %s: %s", path, exc)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.judge_backend = settings.judge_backend
    app.state.judge_model = settings.judge_model

    judge = _load_judge(settings)
    config = EvaluatorConfig()
    app.state.edu_config = config

    if judge is not None:
        mcq_fs = _load_few_shot("mcq_examples.json")
        kp_fs = _load_few_shot("kp_examples.json")
        app.state.mcq_evaluator = MCQEvaluator(judge=judge, config=config, few_shot=mcq_fs)
        app.state.kp_evaluator = KPEvaluator(judge=judge, config=config, few_shot=kp_fs)
    else:
        app.state.mcq_evaluator = None
        app.state.kp_evaluator = None

    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="HEF-J v2",
        description="Hybrid Entropy Filtered Judge — 两页 Web 应用 + 真实后端",
        version="0.2.0",
        lifespan=lifespan,
    )

    settings = get_settings()
    if settings.enable_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    app.include_router(safety_router.router)
    app.include_router(edu_router.router)

    @app.get("/api/health")
    async def api_health():
        return {
            "ok": True,
            "version": app.version,
            "safety_configured": bool(settings.nvidia_api_key),
            "judge_backend": settings.judge_backend,
            "judge_model": settings.judge_model,
        }

    if UI_DIR.exists():
        # 注意：StaticFiles 必须挂载在 "/" 并放在所有 /api/* 路由之后；
        # html=True 会自动把 GET "/" 解析为 index.html，同时让 /app.js、/style.css 等
        # 相对路径资源能够被正确托管。
        app.mount(
            "/",
            StaticFiles(directory=str(UI_DIR), html=True),
            name="ui",
        )
    else:
        logger.warning("UI 目录 %s 不存在，静态前端未挂载", UI_DIR)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)

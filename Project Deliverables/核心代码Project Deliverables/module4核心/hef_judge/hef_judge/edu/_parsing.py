"""
JSON 输出解析工具 (多层 fallback)

裁判模型可能返回：
- 纯净 JSON
- 含 ```json 围栏的代码块
- 带前后缀解释的 JSON
- 半结构化文本

本工具依次尝试以上格式，最终兜底为 None。
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional


_CODE_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_BRACE_BLOCK = re.compile(r"\{[\s\S]*\}", re.DOTALL)


def try_parse_json(text: str) -> Optional[dict[str, Any]]:
    """
    多层 fallback 解析 JSON：
      1. 直接 json.loads
      2. 去除 ```json...``` 围栏
      3. 提取第一个 `{...}` 大括号块
      4. 失败 → None
    """
    if not text:
        return None

    text = text.strip()

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass

    m = _CODE_FENCE.search(text)
    if m:
        try:
            parsed = json.loads(m.group(1))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            pass

    m = _BRACE_BLOCK.search(text)
    if m:
        snippet = m.group(0)
        try:
            parsed = json.loads(snippet)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            # 尝试单引号 → 双引号
            try:
                parsed = json.loads(snippet.replace("'", '"'))
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                pass

    return None


def extract_dim_scores(
    parsed: dict[str, Any],
    dim_keys: tuple[str, ...],
    fallback_score: float = 3.0,
) -> dict[str, dict[str, Any]]:
    """
    从解析后的 JSON 中抽取维度数据，统一成 {key: {score, feedback}}。
    支持 dimensions 列表或扁平 dict 两种格式。
    """
    out: dict[str, dict[str, Any]] = {
        k: {"score": fallback_score, "feedback": ""} for k in dim_keys
    }

    if not isinstance(parsed, dict):
        return out

    dims = parsed.get("dimensions")
    if isinstance(dims, list):
        for d in dims:
            if not isinstance(d, dict):
                continue
            name = d.get("name")
            if name in out:
                try:
                    out[name]["score"] = float(d.get("score", fallback_score))
                except Exception:
                    pass
                out[name]["feedback"] = str(d.get("feedback", ""))

    # 扁平 dict 形式
    for k in dim_keys:
        if k in parsed and isinstance(parsed[k], (int, float)):
            out[k]["score"] = float(parsed[k])

    return out


__all__ = ["try_parse_json", "extract_dim_scores"]

"""
Few-Shot 示例管理器

支持 random / diverse 两种抽样策略，格式化为提示词片段。
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable, Optional

from .models import FewShotExample


class FewShotManager:
    """Few-Shot 示例管理器"""

    def __init__(
        self,
        examples: Optional[Iterable[FewShotExample | dict]] = None,
        seed: Optional[int] = None,
    ):
        self.examples: list[FewShotExample] = []
        if examples:
            for ex in examples:
                self.add_example(ex)
        self._rng = random.Random(seed)

    # ------------------------------------------------------------------
    # 构造
    # ------------------------------------------------------------------

    @classmethod
    def from_json_file(cls, path: str | Path, seed: Optional[int] = None) -> "FewShotManager":
        path = Path(path)
        if not path.exists():
            return cls(seed=seed)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(examples=data, seed=seed)

    # ------------------------------------------------------------------
    # 操作
    # ------------------------------------------------------------------

    def add_example(self, example: FewShotExample | dict) -> None:
        if isinstance(example, FewShotExample):
            self.examples.append(example)
            return

        if not isinstance(example, dict):
            raise TypeError(f"example 必须是 FewShotExample 或 dict，got {type(example)}")

        self.examples.append(
            FewShotExample(
                input_data=example.get("input_data") or example.get("input") or {},
                expected_output=example.get("expected_output") or example.get("output") or {},
                explanation=example.get("explanation", ""),
                tags=example.get("tags", []),
            )
        )

    def select(
        self,
        k: int = 3,
        strategy: str = "random",
        tags: Optional[list[str]] = None,
    ) -> list[FewShotExample]:
        """选择 k 个示例 (random / diverse)"""
        pool = self.examples
        if tags:
            tag_set = set(tags)
            pool = [e for e in pool if tag_set & set(e.tags or [])] or pool

        if not pool or k <= 0:
            return []

        if strategy == "random":
            return self._rng.sample(pool, min(k, len(pool)))

        if strategy == "diverse":
            # 按 tag 多样性贪心选择
            selected: list[FewShotExample] = []
            used_tags: set[str] = set()
            remaining = list(pool)
            while remaining and len(selected) < k:
                best = max(
                    remaining,
                    key=lambda e: len(set(e.tags or []) - used_tags),
                )
                selected.append(best)
                used_tags.update(best.tags or [])
                remaining.remove(best)
            return selected

        raise ValueError(f"Unknown few-shot strategy: {strategy}")

    # ------------------------------------------------------------------
    # 格式化
    # ------------------------------------------------------------------

    def format_section(self, examples: list[FewShotExample]) -> str:
        """返回可注入 {few_shot_section} 的字符串"""
        if not examples:
            return ""
        lines = ["###参考示例 (Few-Shot):"]
        for i, ex in enumerate(examples, 1):
            lines.append(f"示例 {i}:")
            lines.append(f"输入: {json.dumps(ex.input_data, ensure_ascii=False)}")
            lines.append(f"评估: {json.dumps(ex.expected_output, ensure_ascii=False)}")
            if ex.explanation:
                lines.append(f"说明: {ex.explanation}")
            lines.append("")
        return "\n".join(lines)

    def select_and_format(
        self,
        k: int = 3,
        strategy: str = "random",
        tags: Optional[list[str]] = None,
    ) -> str:
        return self.format_section(self.select(k=k, strategy=strategy, tags=tags))


__all__ = ["FewShotManager"]

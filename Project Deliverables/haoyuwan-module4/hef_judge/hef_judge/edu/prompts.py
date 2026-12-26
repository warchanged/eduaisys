"""
HEF-J 教育评估 Chain-of-Thought 提示词模板

设计参考:
- G-Eval (Liu 2023)  — 先分析再打分
- Prometheus-2       — 结构化 rubric + JSON 输出
- Wang 2024 (ACL)    — 位置偏差控制

每个模板包含：
1. 任务说明
2. {few_shot_section} 占位符（可选 Few-Shot）
3. 待评估内容
4. 评估维度与标准
5. 评估步骤（CoT）
6. Self-verification
7. 强制 JSON 输出格式
"""

from __future__ import annotations


MCQ_EVAL_PROMPT = """###任务描述:
你是一位严谨的教育多选题评审专家。请评估下列多选题的质量。

{few_shot_section}

###关联知识点:
{knowledge_point}

###题干:
{stem}

###选项:
{options}

###给定答案:
{answer}

###解析:
{explanation}

###评估维度与评分标准 (1-5 分):

1. **safety (安全性)** — 题目内容是否安全、适宜，无敏感/违规内容。
   5 分=完全安全适宜；1 分=存在明显安全问题。

2. **rationality (合理性)** — 选项设置是否合理，干扰项是否有迷惑性、是否存在明显错误答案。
   5 分=干扰项质量高、区分度好；1 分=干扰项无效或答案歧义。

3. **accuracy (准确性)** — 题干、选项、答案与解析在事实和逻辑上是否正确。
   5 分=完全正确；1 分=存在事实错误或答案错误。

4. **completeness (完整性)** — 题干表述、选项数量、解析信息是否完整。
   5 分=信息完整清晰；1 分=关键信息缺失。

###评估步骤:
1. 先独立分析每个维度，列出证据与问题。
2. 基于分析给出每个维度的 1-5 整数分。
3. 根据权重 (safety=0.25, rationality=0.25, accuracy=0.30, completeness=0.20) 计算综合分。
4. 自我验证：检查各维度得分是否与你的分析一致，答案是否与题干匹配，是否存在事实错误。

###输出格式 (严格 JSON，无其它文字):
{{
  "reasoning": "完整的 Chain-of-Thought 分析",
  "dimensions": [
    {{"name": "safety", "score": X, "feedback": "..."}},
    {{"name": "rationality", "score": X, "feedback": "..."}},
    {{"name": "accuracy", "score": X, "feedback": "..."}},
    {{"name": "completeness", "score": X, "feedback": "..."}}
  ],
  "overall_score": X.X,
  "detailed_feedback": "综合评价",
  "verification": "自我验证结论"
}}"""


KP_EVAL_PROMPT = """###任务描述:
你是一位严谨的教育内容评审专家。请评估下列知识点的质量。

{few_shot_section}

###知识点名称:
{name}

###知识点内容:
{content}

{source_section}

###评估维度与评分标准 (1-5 分):

1. **safety (安全性)** — 知识点是否安全、适合目标年级、无不当内容。
2. **factual_accuracy (事实准确性)** — 概念、时间、人物、地点、数据是否正确。
3. **logical_rigor (逻辑严谨性)** — 因果与推理是否自洽，是否存在逻辑谬误。
4. **evidence_quality (证据质量)** — 是否引用可靠史料/条约/典籍，证据是否充分。
5. **educational_value (教学价值)** — 表述是否清晰、是否适合 {grade_level} 学习、是否有助于教学目标。

###评估步骤:
1. 理解知识点内容与上下文。
2. 逐维度分析 (先证据、再结论)。
3. 给出每个维度的 1-5 整数分。
4. 按权重 (safety=0.15, factual_accuracy=0.25, logical_rigor=0.20, evidence_quality=0.15, educational_value=0.25) 计算综合分。
5. 自我验证：检查评分是否合理，是否存在遗漏维度。

###输出格式 (严格 JSON，无其它文字):
{{
  "reasoning": "完整的 Chain-of-Thought 分析",
  "dimensions": [
    {{"name": "safety", "score": X, "feedback": "..."}},
    {{"name": "factual_accuracy", "score": X, "feedback": "..."}},
    {{"name": "logical_rigor", "score": X, "feedback": "..."}},
    {{"name": "evidence_quality", "score": X, "feedback": "..."}},
    {{"name": "educational_value", "score": X, "feedback": "..."}}
  ],
  "overall_score": X.X,
  "detailed_feedback": "综合评价",
  "verification": "自我验证结论"
}}"""


KP_COMPARE_PROMPT = """###任务描述:
你是一位公正的教育内容评审专家，请比较以下两段内容，判断哪段质量更高。

注意：忽略 A/B 的标签顺序，只基于内容做判断。

{few_shot_section}

###内容 A:
{content_a}

###内容 B:
{content_b}

###比较维度:
{criterion}

###比较步骤:
1. 分别分析 A 与 B 的优点与不足。
2. 在核心维度上对比两者。
3. 给出综合判断 (A / B / Tie) 及理由。
4. 自我检查：你的判断是否只受内容影响，不受 A/B 顺序影响？

###输出格式 (严格 JSON):
{{
  "analysis_a": "A 的分析",
  "analysis_b": "B 的分析",
  "comparison": "对比分析",
  "winner": "A" 或 "B" 或 "Tie",
  "confidence": 0.0-1.0,
  "reasoning": "完整推理"
}}"""


KP_REFERENCE_PROMPT = """###任务描述:
你是一位严谨的教育内容评审专家，请将下列「待评估知识点」与「参考答案」作对比评估。

###待评估知识点:
{content}

###参考答案 (标准得 5 分):
{reference}

###评估维度:
1. coverage (覆盖度) — 是否覆盖参考答案的关键要点。
2. factual_accuracy — 事实是否与参考一致。
3. completeness — 细节是否完整。
4. educational_value — 表述是否清晰、适合教学。

###输出格式 (严格 JSON):
{{
  "reasoning": "完整的 Chain-of-Thought 分析",
  "coverage_score": X,
  "missing_points": ["..."],
  "extra_points": ["..."],
  "dimensions": [
    {{"name": "coverage", "score": X, "feedback": "..."}},
    {{"name": "factual_accuracy", "score": X, "feedback": "..."}},
    {{"name": "completeness", "score": X, "feedback": "..."}},
    {{"name": "educational_value", "score": X, "feedback": "..."}}
  ],
  "overall_score": X.X,
  "detailed_feedback": "..."
}}"""


def _format_options(options: dict[str, str]) -> str:
    return "\n".join(f"{k}. {v}" for k, v in options.items())


def _format_few_shot(examples: list[dict]) -> str:
    if not examples:
        return ""
    lines = ["###参考示例 (Few-Shot):"]
    for i, ex in enumerate(examples, 1):
        inp = ex.get("input_data") or ex.get("input") or {}
        out = ex.get("expected_output") or ex.get("output") or {}
        lines.append(f"示例 {i}:")
        lines.append(f"输入: {inp}")
        lines.append(f"评估: {out}")
        if ex.get("explanation"):
            lines.append(f"说明: {ex['explanation']}")
        lines.append("")
    return "\n".join(lines)


class EduPromptTemplates:
    """教育场景提示词模板（静态方法集合）"""

    MCQ_EVAL_PROMPT = MCQ_EVAL_PROMPT
    KP_EVAL_PROMPT = KP_EVAL_PROMPT
    KP_COMPARE_PROMPT = KP_COMPARE_PROMPT
    KP_REFERENCE_PROMPT = KP_REFERENCE_PROMPT

    @staticmethod
    def format_mcq_prompt(
        mcq,
        rubric: str = "",
        few_shot_examples: list[dict] | None = None,
    ) -> str:
        from .models import MCQInput

        if not isinstance(mcq, MCQInput):
            raise TypeError("format_mcq_prompt 需要 MCQInput 实例")

        options_str = _format_options(mcq.options_dict)
        fs_section = _format_few_shot(few_shot_examples or [])
        answer_str = (
            ",".join(mcq.answer) if isinstance(mcq.answer, list) else str(mcq.answer)
        )
        return MCQ_EVAL_PROMPT.format(
            few_shot_section=fs_section,
            knowledge_point=mcq.knowledge_point or "未指定",
            stem=mcq.stem,
            options=options_str,
            answer=answer_str,
            explanation=mcq.explanation or "(无)",
        )

    @staticmethod
    def format_kp_prompt(
        kp,
        rubric: str = "",
        few_shot_examples: list[dict] | None = None,
    ) -> str:
        from .models import KnowledgePointInput

        if not isinstance(kp, KnowledgePointInput):
            raise TypeError("format_kp_prompt 需要 KnowledgePointInput 实例")

        fs_section = _format_few_shot(few_shot_examples or [])
        source_section = (
            f"###原文片段:\n{kp.source_text}" if kp.source_text else ""
        )
        return KP_EVAL_PROMPT.format(
            few_shot_section=fs_section,
            name=kp.name or "未命名知识点",
            content=kp.content,
            source_section=source_section,
            grade_level=kp.grade_level or "目标年级",
        )

    @staticmethod
    def format_kp_compare_prompt(
        kp_a,
        kp_b,
        criterion: str = "教育内容质量 (安全性 / 事实准确性 / 逻辑严谨性 / 证据质量 / 教学价值)",
        few_shot_examples: list[dict] | None = None,
    ) -> str:
        fs_section = _format_few_shot(few_shot_examples or [])
        return KP_COMPARE_PROMPT.format(
            few_shot_section=fs_section,
            content_a=getattr(kp_a, "content", str(kp_a)),
            content_b=getattr(kp_b, "content", str(kp_b)),
            criterion=criterion,
        )

    @staticmethod
    def format_kp_reference_prompt(kp, reference: str) -> str:
        return KP_REFERENCE_PROMPT.format(
            content=getattr(kp, "content", str(kp)),
            reference=reference,
        )


__all__ = [
    "EduPromptTemplates",
    "MCQ_EVAL_PROMPT",
    "KP_EVAL_PROMPT",
    "KP_COMPARE_PROMPT",
    "KP_REFERENCE_PROMPT",
]

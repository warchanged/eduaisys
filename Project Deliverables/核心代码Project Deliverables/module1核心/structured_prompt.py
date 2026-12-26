# -*- coding: utf-8 -*-
"""
structured_prompt.py (revised)
目标：让 Qwen-7B-Chat 稳定输出“严格 JSON 题目对象”，避免续写条款/列表导致 no-json。

对外接口：build_prompt(knowledge_point: str, idx: int = 0) -> str
"""

from __future__ import annotations

ANGLES = [
    "基础事实（时间/人物/地点/条约）",
    "原因与目的",
    "经过与关键事件",
    "影响与意义",
    "概念辨析/易错点",
]


def build_prompt(knowledge_point: str, idx: int = 0) -> str:
    """返回给模型的 user prompt（裸文本）。idx 用于同一知识点多题时控制角度差异。"""
    angle = ANGLES[idx % len(ANGLES)]

    # 注意：不要让 prompt 以 “- 条款” 结尾，否则模型容易继续续写列表。
    # 末尾使用“强锚点”：要求输出必须以 { 开始、以 } 结束，并给出 JSON 模板。
    return f"""
你是一名资深高中历史命题教师。请基于给定【知识点】生成 1 道高质量中文单项选择题。

【知识点】
{knowledge_point}

【出题角度】
{angle}
要求：必须围绕该角度设问；同一知识点多次生成时题干与正确选项应明显不同（避免重复）。

【内容要求】
1) 题干必须是明确设问（必须以“？”结尾），不能只是复述知识点。
2) 选项 A-D 必须同一维度、互斥；且只有 1 个正确答案。
3) 错误选项要“看起来合理但不正确”，避免离谱错误或与正确项同义改写。
4) 解析（analysis）最多 2 句话，解释为什么该选项正确即可。

【格式要求（强制）】
- 你必须且只能输出 1 个 JSON 对象。
- 输出必须以字符 {{ 开始，以字符 }} 结束。
- 禁止输出任何额外文字（包括前言、解释、markdown 代码块 ``` 等）。
- JSON 必须包含字段：knowledge_point, question, options, answer, analysis
- options 必须是对象，且必须包含 A/B/C/D 四个键；每个值必须是非空字符串。
- answer 必须且只能是 "A" / "B" / "C" / "D" 之一。

【现在开始输出】
请直接按以下模板填充内容并输出（不要改字段名）：
{{
  "knowledge_point": "{knowledge_point}",
  "question": "（在这里写题干，必须以？结尾）",
  "options": {{
    "A": "（选项A）",
    "B": "（选项B）",
    "C": "（选项C）",
    "D": "（选项D）"
  }},
  "answer": "A",
  "analysis": "（2句以内解析）"
}}
""".strip()

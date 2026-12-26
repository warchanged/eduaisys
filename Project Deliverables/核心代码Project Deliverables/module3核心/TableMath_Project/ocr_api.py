import os
import base64
import json
import re
from openai import OpenAI


class KimiOCR:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.environ.get("MOONSHOT_API_KEY")
        self.client = OpenAI(
            api_key=self.api_key,
            base_url="https://api.moonshot.cn/v1",
        )

    def image_to_base64(self, image_path):
        with open(image_path, "rb") as f:
            image_data = f.read()
        ext = os.path.splitext(image_path)[1]
        return f"data:image/{ext};base64,{base64.b64encode(image_data).decode('utf-8')}"

    def get_structured_data(self, image_path):
        image_url = self.image_to_base64(image_path)

        # 构建精细化的提示词
        system_content = (
            "你是一个专业的数学题目 OCR 识别助手。你的任务是识别图片中的表格和题目文本。\n"
            "图片顶部是一个表格，底部的一行是题目文本 (problem_text)。\n"
            "请严格按照以下 JSON 格式返回结果，不要包含任何额外的解释或 Markdown 格式标记：\n"
            "{"
            "  \"problem_text\": \"题目内容\","
            "  \"table\": [[\"行1列1\", \"行1列2\"], [\"行2列1\", \"行2列2\"]]"
            "}\n"
            "规则：\n"
            "1. 如果表格单元格为空，请识别为 \"\" (空字符串)。\n"
            "2. 保持数字、百分比和单位的完整性。\n"
            "3. 题目文本必须提取图片最底部的完整文字。"
        )

        # 样例数据，放入 user prompt 中引导
        examples = (
            "输出样例 1 (普通数据)：\n"
            "{\"problem_text\": \"请计算所有产品的总花费。\", \"table\": [[\"产品\", \"价格\", \"数量\", \"总花费\"], [\"苹果\", \"2\", \"3\", \"6\"], [\"香蕉\", \"4\", \"5\", \"20\"], [\"橘子\", \"7\", \"8\", \"56\"]]}\n"
            "输出样例 2 (带空单元格)：\n"
            "{\"problem_text\": \"已知所有产品的总花费之和为82，请计算并填补表格中橘子的总花费。\", \"table\": [[\"产品\", \"价格\", \"数量\", \"总花费\"], [\"苹果\", \"2\", \"3\", \"6\"], [\"香蕉\", \"4\", \"5\", \"20\"], [\"橘子\", \"7\", \"8\", \"\"]]}"
        )

        try:
            completion = self.client.chat.completions.create(
                model="kimi-k2.5",
                messages=[
                    {"role": "system", "content": system_content},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": f"请识别这张图片。参考样例格式：\n{examples}"},
                        ],
                    },
                ],
                temperature=1,  # 降低随机性，保证格式稳定
            )

            raw_content = completion.choices[0].message.content
            # 使用正则提取 JSON 部分，防止模型输出 Markdown 代码块标签
            json_match = re.search(r'\{.*\}', raw_content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                raise ValueError("模型未返回有效的 JSON 格式")
        except Exception as e:
            print(f"OCR API 调用失败: {e}")
            return None
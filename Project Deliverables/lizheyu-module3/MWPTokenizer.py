import jieba
import re


class MWPTokenizer:
    def __init__(self):
        pass

    def tokenize(self, text):
        # 2. 定义正则表达式模式，优先匹配数学相关的特殊格式
        # 顺序很重要：先匹配复杂的（带括号的分数、百分数），再匹配简单的（小数、整数）
        # 模式解释：
        # \(\d+/\d+\)   : 匹配 (1/5) 这种带括号的分数
        # \d+(?:\.\d+)?%: 匹配 75% 或 7.5% 这种百分数
        # \d+(?:\.\d+)? : 匹配 7.2 或 250 这种小数或整数
        pattern = r'(\(\d+/\d+\)|\d+/\d+|\d+(?:\.\d+)?%|\d+(?:\.\d+)?)'

        # 3. 使用正则切分，保留匹配到的分隔符（即数字部分）
        parts = re.split(pattern, text)

        tokens = []
        for part in parts:
            if not part:
                continue

            # 如果是正则匹配到的数字/公式，直接作为一个词保留
            if re.fullmatch(pattern, part):
                tokens.append(part)
            else:
                # 4. 如果是普通文本，使用 Jieba 进行精确模式分词
                # 过滤掉纯空格
                subs = jieba.lcut(part)
                for sub in subs:
                    if sub.strip():
                        tokens.append(sub)

        return tokens
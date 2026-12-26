import re, json, math
from collections import Counter

STOPWORDS = set("""
的 了 是 在 有 和 与 或 也 都 被 将 从 对 为 以 及 其 这 那 之
中 上 下 年 月 日 时 后 前 来 去 到 于 而 但 如 可 不 又 各
会 由 把 让 使 通过 因为 所以 虽然 但是 然而 因此 并且 并 一
二 三 四 五 六 七 八 九 十 百 千 万 亿 第 次 个 种 些 等 们
它 他 她 我 你 您 哪 什么 怎么 如何 为什么 哪里 谁 何时
""".split())

def tokenize(text):
    if not text:
        return []
    text = re.sub(r'[^\u4e00-\u9fff0-9a-zA-Z]', ' ', text)
    tokens = []
    parts = text.split()
    for part in parts:
        if not part:
            continue
        chinese = re.findall(r'[\u4e00-\u9fff]+', part)
        for seg in chinese:
            for i in range(len(seg)-1):
                tokens.append(seg[i:i+2])
            for i in range(len(seg)-2):
                tokens.append(seg[i:i+3])
            for i in range(len(seg)-3):
                tokens.append(seg[i:i+4])
            tokens.extend(list(seg))
        nums = re.findall(r'[0-9]+', part)
        tokens.extend(nums)
    tokens = [t for t in tokens if t not in STOPWORDS and not (len(t)==1 and '\u4e00'<=t<='\u9fff')]
    return tokens

class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1 = k1
        self.b  = b
        self.corpus = corpus
        self.N = len(corpus)
        self.avgdl = sum(len(d) for d in corpus) / max(self.N, 1)
        self.df = {}
        for doc in corpus:
            for term in set(doc):
                self.df[term] = self.df.get(term, 0) + 1
        self.idf = {}
        for term, df in self.df.items():
            self.idf[term] = math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def score(self, query_tokens, doc_idx):
        doc = self.corpus[doc_idx]
        dl  = len(doc)
        tf_map = Counter(doc)
        score  = 0.0
        for term in query_tokens:
            if term not in self.idf:
                continue
            tf  = tf_map.get(term, 0)
            num = tf * (self.k1 + 1)
            den = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += self.idf[term] * num / den
        return score

    def get_scores(self, query_tokens):
        return [self.score(query_tokens, i) for i in range(self.N)]

    def get_top_n(self, query_tokens, n=5):
        scores = self.get_scores(query_tokens)
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])
        return ranked[:n]

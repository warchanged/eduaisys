"""
构建KP检索语料库
每个KP的文档 = name + aliases + keywords + summary + 所有Atom的claim
"""
import json
from pathlib import Path
from utils import tokenize

DATA = Path("/mnt/user-data/outputs")

def build_kp_corpus():
    # 读取KP
    kps = []
    with open(DATA/"kp_ALL.jsonl", encoding="utf-8") as f:
        for line in f: kps.append(json.loads(line))

    # 读取Atom，按kp_id分组
    atom_claims: dict[str, list[str]] = {}
    with open(DATA/"atoms_ALL.jsonl", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            atom_claims.setdefault(a["kp_id"], []).append(a["claim"])

    corpus = []
    for kp in kps:
        kid = kp["kp_id"]
        # 拼接文档文本（权重：name×3, keywords×2, summary×1, atoms×1）
        parts = (
            [kp["name"]] * 3
            + kp.get("aliases", []) * 2
            + kp.get("keywords", []) * 2
            + [kp.get("summary", "")]
            + atom_claims.get(kid, [])
        )
        doc_text = " ".join(parts)
        doc_tokens = tokenize(doc_text)
        corpus.append({
            "kp_id":    kid,
            "kp_name":  kp["name"],
            "doc_text": doc_text,
            "tokens":   doc_tokens,
            "scope":    kp.get("scope", {}),
        })

    print(f"KP语料库构建完成: {len(corpus)} 个KP")
    for c in corpus[:3]:
        print(f"  {c['kp_id']} | {c['kp_name']} | tokens={len(c['tokens'])}")
    return corpus

if __name__ == "__main__":
    corpus = build_kp_corpus()

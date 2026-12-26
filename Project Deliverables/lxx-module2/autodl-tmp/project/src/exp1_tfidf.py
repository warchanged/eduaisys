"""
实验一：TF-IDF 基线
题目content → TF-IDF向量 → cosine相似度 → Top-K KP
"""
import json, time
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils import tokenize, evaluate

DATA = Path("/mnt/user-data/outputs")

# ── 1. 加载数据 ────────────────────────────────────────────────
def load_data():
    kps = []
    with open(DATA/"kp_ALL.jsonl", encoding="utf-8") as f:
        for line in f: kps.append(json.loads(line))

    atom_claims: dict[str, list[str]] = {}
    with open(DATA/"atoms_ALL.jsonl", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            atom_claims.setdefault(a["kp_id"], []).append(a["claim"])

    # KP文档：name×3 + aliases×2 + keywords×2 + summary + atoms
    kp_docs = []
    for kp in kps:
        kid = kp["kp_id"]
        parts = (
            [kp["name"]] * 3
            + kp.get("aliases", []) * 2
            + kp.get("keywords", []) * 2
            + [kp.get("summary", "")]
            + atom_claims.get(kid, [])
        )
        kp_docs.append(" ".join(parts))

    # 题目
    def load_questions(fname):
        qs = []
        with open(DATA/fname, encoding="utf-8") as f:
            for line in f: qs.append(json.loads(line))
        return qs

    return kps, kp_docs, load_questions("questions_train.jsonl"), \
           load_questions("questions_dev.jsonl"), \
           load_questions("questions_test.jsonl")


# ── 2. 分词器（供sklearn） ─────────────────────────────────────
def tokenizer_fn(text):
    return tokenize(text)


# ── 3. TF-IDF模型 ──────────────────────────────────────────────
def build_tfidf(kp_docs, question_texts=None):
    """
    用KP文档+题目语料共同fit，使IDF更准确
    """
    vectorizer = TfidfVectorizer(
        tokenizer=tokenizer_fn,
        token_pattern=None,
        sublinear_tf=True,       # log(1+tf)
        min_df=1,
        max_df=0.95,
        ngram_range=(1, 1),      # tokenize已经生成n-gram，这里用unigram
    )
    all_docs = kp_docs + (question_texts or [])
    vectorizer.fit(all_docs)
    kp_vecs = vectorizer.transform(kp_docs)
    return vectorizer, kp_vecs


# ── 4. 预测 ────────────────────────────────────────────────────
def predict(vectorizer, kp_vecs, kps, questions, top_k=10):
    """返回每题的预测kp_id列表（按相似度降序）"""
    q_texts = [q["content"] for q in questions]
    q_vecs  = vectorizer.transform(q_texts)
    sims    = cosine_similarity(q_vecs, kp_vecs)  # (n_q, n_kp)

    predictions = []
    for i, q in enumerate(questions):
        ranked_idx  = np.argsort(-sims[i])
        pred_kp_ids = [kps[j]["kp_id"] for j in ranked_idx[:top_k]]
        gold_kp_ids = q["kp_ids"]
        predictions.append({
            "tid":       q.get("tid"),
            "content":   q["content"][:60],
            "pred":      pred_kp_ids,
            "gold":      gold_kp_ids,
            "top1_score": float(sims[i][ranked_idx[0]]),
        })
    return predictions


# ── 5. 主流程 ──────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("实验一：TF-IDF 基线")
    print("=" * 60)

    t0 = time.time()
    kps, kp_docs, train_qs, dev_qs, test_qs = load_data()
    print(f"\n[数据] KP={len(kps)} 训练={len(train_qs)} 验证={len(dev_qs)} 测试={len(test_qs)}")

    # 用训练集题目 + KP文档共同fit
    train_texts = [q["content"] for q in train_qs]
    vectorizer, kp_vecs = build_tfidf(kp_docs, train_texts)
    vocab_size = len(vectorizer.vocabulary_)
    print(f"[TF-IDF] 词汇表大小={vocab_size}  KP向量维度={kp_vecs.shape}")

    build_time = time.time() - t0

    # ── 验证集调优（不同K值）
    print("\n[验证集] 各K值指标:")
    dev_preds = predict(vectorizer, kp_vecs, kps, dev_qs, top_k=10)
    dev_metrics = evaluate(dev_preds, ks=(1, 3, 5, 10))
    for k, v in dev_metrics.items():
        print(f"  {k:<10} {v:.4f}")

    # ── 测试集最终结果
    print("\n[测试集] 最终评测结果:")
    t_infer = time.time()
    test_preds = predict(vectorizer, kp_vecs, kps, test_qs, top_k=10)
    infer_time = (time.time() - t_infer) / len(test_qs) * 1000

    test_metrics = evaluate(test_preds, ks=(1, 3, 5, 10))
    for k, v in test_metrics.items():
        print(f"  {k:<10} {v:.4f}")

    print(f"\n[耗时] 构建={build_time:.2f}s  推理={infer_time:.2f}ms/题")

    # ── 错误分析：Top-5未命中的案例
    misses = [p for p in test_preds if p["gold"] and
              not any(g in p["pred"][:5] for g in p["gold"])]
    print(f"\n[错误分析] Top-5未命中: {len(misses)}/{len(test_preds)}题 ({len(misses)/len(test_preds)*100:.1f}%)")
    print("  典型未命中样例（前5）:")
    for m in misses[:5]:
        print(f"  题干: {m['content'][:50]}")
        print(f"  金标: {m['gold']}  预测Top3: {m['pred'][:3]}")
        print()

    # ── 保存结果
    result = {
        "experiment":   "TF-IDF基线",
        "model":        "TfidfVectorizer(sublinear_tf=True)",
        "vocab_size":   vocab_size,
        "build_time_s": round(build_time, 3),
        "infer_ms_per_q": round(infer_time, 3),
        "dev_metrics":  dev_metrics,
        "test_metrics": test_metrics,
        "test_predictions": test_preds,
    }

    out_path = Path("/mnt/user-data/outputs/exp1_tfidf_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 结果已保存: {out_path}")
    return result


if __name__ == "__main__":
    main()

"""
实验三：双路融合基线（TF-IDF语义路 + BM25关键词路）
分数融合：final_score = α × tfidf_score + (1-α) × bm25_score（归一化后）
"""
import json, time
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils import tokenize, BM25, evaluate

DATA = Path("/mnt/user-data/outputs")


def load_data():
    kps = []
    with open(DATA/"kp_ALL.jsonl", encoding="utf-8") as f:
        for line in f: kps.append(json.loads(line))

    atom_claims: dict[str, list[str]] = {}
    with open(DATA/"atoms_ALL.jsonl", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            atom_claims.setdefault(a["kp_id"], []).append(a["claim"])

    kp_raw_docs = []
    kp_token_docs = []
    for kp in kps:
        kid = kp["kp_id"]
        parts = (
            [kp["name"]] * 3
            + kp.get("aliases", []) * 2
            + kp.get("keywords", []) * 2
            + [kp.get("summary", "")]
            + atom_claims.get(kid, [])
        )
        doc = " ".join(parts)
        kp_raw_docs.append(doc)
        kp_token_docs.append(tokenize(doc))

    def load_q(fname):
        qs = []
        with open(DATA/fname, encoding="utf-8") as f:
            for line in f: qs.append(json.loads(line))
        return qs

    return kps, kp_raw_docs, kp_token_docs, \
           load_q("questions_train.jsonl"), \
           load_q("questions_dev.jsonl"), \
           load_q("questions_test.jsonl")


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Min-Max归一化到[0,1]"""
    mn, mx = scores.min(), scores.max()
    if mx - mn < 1e-10:
        return np.zeros_like(scores)
    return (scores - mn) / (mx - mn)


def fuse_predict(vectorizer, kp_vecs, bm25, kps, questions, alpha=0.5, top_k=10):
    """双路融合预测"""
    predictions = []
    n_kp = len(kps)

    for q in questions:
        # TF-IDF路
        q_vec     = vectorizer.transform([q["content"]])
        tfidf_sim = cosine_similarity(q_vec, kp_vecs)[0]           # (n_kp,)
        tfidf_norm = normalize_scores(tfidf_sim)

        # BM25路
        q_tokens  = tokenize(q["content"])
        bm25_raw  = np.array(bm25.get_scores(q_tokens))            # (n_kp,)
        bm25_norm = normalize_scores(bm25_raw)

        # 融合
        fused = alpha * tfidf_norm + (1 - alpha) * bm25_norm
        ranked_idx = np.argsort(-fused)
        pred_ids   = [kps[j]["kp_id"] for j in ranked_idx[:top_k]]

        predictions.append({
            "tid":        q.get("tid"),
            "content":    q["content"][:60],
            "pred":       pred_ids,
            "gold":       q["kp_ids"],
            "top1_score": float(fused[ranked_idx[0]]),
            "alpha":      alpha,
        })
    return predictions


def main():
    print("=" * 60)
    print("实验三：双路融合基线（TF-IDF + BM25）")
    print("=" * 60)

    t0 = time.time()
    kps, kp_raw, kp_tok, train_qs, dev_qs, test_qs = load_data()
    print(f"\n[数据] KP={len(kps)} 训练={len(train_qs)} 验证={len(dev_qs)} 测试={len(test_qs)}")

    # 建模
    train_texts = [q["content"] for q in train_qs]
    vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None,
                                 sublinear_tf=True, min_df=1, max_df=0.95)
    vectorizer.fit(kp_raw + train_texts)
    kp_vecs = vectorizer.transform(kp_raw)
    bm25    = BM25(kp_tok, k1=1.5, b=0.75)

    build_time = time.time() - t0
    print(f"[模型] TF-IDF词汇={len(vectorizer.vocabulary_)}  BM25语料={len(kp_tok)}篇")

    # ── alpha超参搜索（验证集）
    print("\n[α搜索] α = TF-IDF权重，(1-α) = BM25权重：")
    best_hit1, best_alpha = 0.0, 0.5
    alpha_results = {}
    for alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        preds = fuse_predict(vectorizer, kp_vecs, bm25, kps, dev_qs, alpha=alpha, top_k=5)
        m = evaluate(preds, ks=(1, 3, 5))
        alpha_results[alpha] = m
        marker = " ← best" if m["Hit@1"] > best_hit1 else ""
        print(f"  α={alpha:.1f}  Hit@1={m['Hit@1']:.4f}  Hit@3={m['Hit@3']:.4f}  "
              f"NDCG@5={m['NDCG@5']:.4f}{marker}")
        if m["Hit@1"] > best_hit1:
            best_hit1 = m["Hit@1"]
            best_alpha = alpha

    print(f"\n最佳α = {best_alpha}")

    # ── 验证集完整指标
    print("\n[验证集] 最佳α下各K值指标:")
    dev_preds   = fuse_predict(vectorizer, kp_vecs, bm25, kps, dev_qs,
                               alpha=best_alpha, top_k=10)
    dev_metrics = evaluate(dev_preds, ks=(1, 3, 5, 10))
    for k, v in dev_metrics.items():
        print(f"  {k:<10} {v:.4f}")

    # ── 测试集
    print("\n[测试集] 最终评测结果:")
    t_infer    = time.time()
    test_preds = fuse_predict(vectorizer, kp_vecs, bm25, kps, test_qs,
                              alpha=best_alpha, top_k=10)
    infer_time = (time.time() - t_infer) / len(test_qs) * 1000
    test_metrics = evaluate(test_preds, ks=(1, 3, 5, 10))
    for k, v in test_metrics.items():
        print(f"  {k:<10} {v:.4f}")

    print(f"\n[耗时] 构建={build_time:.2f}s  推理={infer_time:.2f}ms/题")

    # 错误分析
    misses = [p for p in test_preds if p["gold"] and
              not any(g in p["pred"][:5] for g in p["gold"])]
    print(f"\n[错误分析] Top-5未命中: {len(misses)}/{len(test_preds)}题")

    result = {
        "experiment":       "双路融合基线",
        "model":            f"TF-IDF(α={best_alpha}) + BM25(1-α={round(1-best_alpha,1)})",
        "best_alpha":       best_alpha,
        "alpha_search":     {str(a): m for a, m in alpha_results.items()},
        "build_time_s":     round(build_time, 3),
        "infer_ms_per_q":   round(infer_time, 3),
        "dev_metrics":      dev_metrics,
        "test_metrics":     test_metrics,
        "test_predictions": test_preds,
    }
    out_path = Path("/mnt/user-data/outputs/exp3_fusion_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 结果已保存: {out_path}")
    return result


if __name__ == "__main__":
    main()

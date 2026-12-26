"""
实验二：BM25 关键词路基线
题目content → BM25检索 → Top-K KP
"""
import json, time
import numpy as np
from pathlib import Path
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
        kp_docs.append(tokenize(" ".join(parts)))

    def load_q(fname):
        qs = []
        with open(DATA/fname, encoding="utf-8") as f:
            for line in f: qs.append(json.loads(line))
        return qs

    return kps, kp_docs, load_q("questions_train.jsonl"), \
           load_q("questions_dev.jsonl"), load_q("questions_test.jsonl")


def predict(bm25, kps, questions, top_k=10):
    predictions = []
    for q in questions:
        q_tokens = tokenize(q["content"])
        ranked   = bm25.get_top_n(q_tokens, n=top_k)
        pred_ids = [kps[idx]["kp_id"] for idx, _ in ranked]
        predictions.append({
            "tid":        q.get("tid"),
            "content":    q["content"][:60],
            "pred":       pred_ids,
            "gold":       q["kp_ids"],
            "top1_score": ranked[0][1] if ranked else 0.0,
        })
    return predictions


def main():
    print("=" * 60)
    print("实验二：BM25 关键词路基线")
    print("=" * 60)

    t0 = time.time()
    kps, kp_tokens, train_qs, dev_qs, test_qs = load_data()
    print(f"\n[数据] KP={len(kps)} 训练={len(train_qs)} 验证={len(dev_qs)} 测试={len(test_qs)}")

    # ── BM25参数搜索（在验证集上）
    print("\n[BM25参数搜索] k1 × b：")
    best_hit1, best_params = 0.0, (1.5, 0.75)
    for k1 in [0.5, 1.0, 1.5, 2.0]:
        for b in [0.5, 0.75, 1.0]:
            bm = BM25(kp_tokens, k1=k1, b=b)
            preds = predict(bm, kps, dev_qs, top_k=5)
            m = evaluate(preds, ks=(1, 3, 5))
            hit1 = m["Hit@1"]
            marker = " ← best" if hit1 > best_hit1 else ""
            print(f"  k1={k1} b={b}  Hit@1={hit1:.4f} Hit@3={m['Hit@3']:.4f}{marker}")
            if hit1 > best_hit1:
                best_hit1 = hit1
                best_params = (k1, b)

    k1, b = best_params
    print(f"\n最佳参数: k1={k1}, b={b}")

    build_time = time.time() - t0
    bm25 = BM25(kp_tokens, k1=k1, b=b)

    # ── 验证集
    print("\n[验证集] 最佳参数下各K值指标:")
    dev_preds   = predict(bm25, kps, dev_qs, top_k=10)
    dev_metrics = evaluate(dev_preds, ks=(1, 3, 5, 10))
    for k, v in dev_metrics.items():
        print(f"  {k:<10} {v:.4f}")

    # ── 测试集
    print("\n[测试集] 最终评测结果:")
    t_infer   = time.time()
    test_preds = predict(bm25, kps, test_qs, top_k=10)
    infer_time = (time.time() - t_infer) / len(test_qs) * 1000
    test_metrics = evaluate(test_preds, ks=(1, 3, 5, 10))
    for k, v in test_metrics.items():
        print(f"  {k:<10} {v:.4f}")

    print(f"\n[耗时] 构建={build_time:.2f}s  推理={infer_time:.2f}ms/题")

    # 错误分析
    misses = [p for p in test_preds if p["gold"] and
              not any(g in p["pred"][:5] for g in p["gold"])]
    print(f"\n[错误分析] Top-5未命中: {len(misses)}/{len(test_preds)}题 ({len(misses)/len(test_preds)*100:.1f}%)")

    result = {
        "experiment":     "BM25基线",
        "model":          f"BM25(k1={k1}, b={b})",
        "best_params":    {"k1": k1, "b": b},
        "build_time_s":   round(build_time, 3),
        "infer_ms_per_q": round(infer_time, 3),
        "dev_metrics":    dev_metrics,
        "test_metrics":   test_metrics,
        "test_predictions": test_preds,
    }
    out_path = Path("/mnt/user-data/outputs/exp2_bm25_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 结果已保存: {out_path}")
    return result


if __name__ == "__main__":
    main()

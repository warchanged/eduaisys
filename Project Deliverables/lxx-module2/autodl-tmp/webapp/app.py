# -*- coding: utf-8 -*-
import os, json, time
import numpy as np
import jieba
from flask import Flask, request, Response, render_template
from flask_cors import CORS
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss

app = Flask(__name__)
CORS(app)

PROJECT_DIR = "/root/autodl-tmp/project"
KP_ALL_PATH = f"{PROJECT_DIR}/kp_dataset/kp_ALL.jsonl"
Q_LABELED   = f"{PROJECT_DIR}/data/raw/questions_labeled.jsonl"
SBERT_PATH  = "/root/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/e8f8c211226b894fcb81acc59f3b34ba3efd5f42"

g = {}

def ok(data):
    return Response(json.dumps(data, ensure_ascii=False), mimetype="application/json")

def err(msg, code=400):
    return Response(json.dumps({"error": msg}, ensure_ascii=False), status=code, mimetype="application/json")

def load_kp_data():
    kps = []
    with open(KP_ALL_PATH) as f:
        for line in f:
            kps.append(json.loads(line.strip()))
    print(f"[KP] 加载 {len(kps)} 个知识点")
    return kps

def load_questions():
    questions = []
    with open(Q_LABELED) as f:
        for line in f:
            questions.append(json.loads(line.strip()))
    print(f"[Q] 加载 {len(questions)} 道题目")
    return questions

def build_kp_corpus(kps):
    corpus = []
    for kp in kps:
        text = kp.get("name","") + "。" + kp.get("summary","")
        kws = kp.get("keywords", [])
        if kws:
            text += "。" + "，".join(kws)
        corpus.append(text)
    return corpus

def tokenize_zh(text):
    return list(jieba.cut(text))

def initialize():
    print("="*50)
    print("初始化演示系统...")
    g["kps"] = load_kp_data()
    g["kp_corpus"] = build_kp_corpus(g["kps"])
    g["questions"] = load_questions()

    print("[BM25] 构建KP索引...")
    tokenized = [tokenize_zh(doc) for doc in g["kp_corpus"]]
    g["bm25_kp"] = BM25Okapi(tokenized)

    print(f"[SBERT] 加载模型...")
    g["sbert"] = SentenceTransformer(SBERT_PATH)
    print("[SBERT] 加载完成")

    print("[SBERT] 预计算KP embeddings...")
    kp_embs = g["sbert"].encode(g["kp_corpus"], batch_size=64,
                                show_progress_bar=True, normalize_embeddings=True)
    kp_embs = np.array(kp_embs, dtype=np.float32)
    g["kp_index"] = faiss.IndexFlatIP(kp_embs.shape[1])
    g["kp_index"].add(kp_embs)
    g["kp_embeddings"] = kp_embs
    print(f"[FAISS] KP索引构建完成，{g['kp_index'].ntotal} 条")

    print("[SBERT] 预计算题目embeddings...")
    q_texts = [q.get("content","") for q in g["questions"]]
    q_embs = g["sbert"].encode(q_texts, batch_size=64,
                               show_progress_bar=True, normalize_embeddings=True)
    q_embs = np.array(q_embs, dtype=np.float32)
    g["q_index"] = faiss.IndexFlatIP(q_embs.shape[1])
    g["q_index"].add(q_embs)
    g["q_embeddings"] = q_embs
    print(f"[FAISS] 题目索引构建完成，{g['q_index'].ntotal} 条")

    print("="*50)
    print("✅ 系统初始化完成！")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/status")
def status():
    return ok({
        "status": "ok",
        "kp_count": len(g.get("kps", [])),
        "question_count": len(g.get("questions", [])),
    })

@app.route("/api/kp_trace", methods=["POST"])
def kp_trace():
    data = request.json
    query = data.get("query","").strip()
    k = min(int(data.get("k", 5)), 10)
    alpha = float(data.get("alpha", 0.3))
    if not query:
        return err("请输入题目文本")
    t0 = time.time()

    tokens = tokenize_zh(query)
    bm25_scores = g["bm25_kp"].get_scores(tokens)
    bm25_norm = bm25_scores / (bm25_scores.max() + 1e-8)

    q_emb = g["sbert"].encode([query], normalize_embeddings=True)[0].astype(np.float32)
    sbert_scores = g["kp_embeddings"].dot(q_emb)
    s_min, s_max = sbert_scores.min(), sbert_scores.max()
    sbert_norm = (sbert_scores - s_min) / (s_max - s_min + 1e-8)

    fusion = alpha * sbert_norm + (1 - alpha) * bm25_norm
    top_idx = np.argsort(fusion)[::-1][:k]

    results = []
    for rank, idx in enumerate(top_idx):
        kp = g["kps"][idx]
        results.append({
            "rank": rank + 1,
            "kp_id": kp.get("kp_id",""),
            "name": kp.get("name",""),
            "summary": kp.get("summary","")[:120],
            "keywords": kp.get("keywords",[])[:6],
            "score": round(float(fusion[idx]), 4),
            "sbert_score": round(float(sbert_norm[idx]), 4),
            "bm25_score": round(float(bm25_norm[idx]), 4),
        })

    return ok({
        "results": results,
        "query": query,
        "k": k,
        "alpha": alpha,
        "elapsed_ms": int((time.time()-t0)*1000)
    })

@app.route("/api/recommend", methods=["POST"])
def recommend():
    data = request.json
    query = data.get("query","").strip()
    k = min(int(data.get("k", 5)), 10)
    if not query:
        return err("请输入题目文本")
    t0 = time.time()

    tokens = tokenize_zh(query)
    bm25_scores = g["bm25_kp"].get_scores(tokens)
    bm25_norm = bm25_scores / (bm25_scores.max() + 1e-8)
    q_emb = g["sbert"].encode([query], normalize_embeddings=True)[0].astype(np.float32)
    sbert_scores = g["kp_embeddings"].dot(q_emb)
    sbert_norm = (sbert_scores - sbert_scores.min()) / (sbert_scores.max() - sbert_scores.min() + 1e-8)
    fusion = 0.3 * sbert_norm + 0.7 * bm25_norm
    top_kp_idx = np.argsort(fusion)[::-1][:3]
    top_kp_ids = set(g["kps"][i].get("kp_id") for i in top_kp_idx)
    top_kp_names = [g["kps"][i].get("name","") for i in top_kp_idx]

    candidate_indices = [
        i for i, q in enumerate(g["questions"])
        if set(q.get("kp_ids",[])) & top_kp_ids
    ]
    if len(candidate_indices) < k * 3:
        candidate_indices = list(range(len(g["questions"])))

    cand_embs = g["q_embeddings"][candidate_indices]
    scores = cand_embs.dot(q_emb)
    top_local = np.argsort(scores)[::-1][:(k+5)]

    results = []
    letters = ["A","B","C","D","E","F"]
    for local_i in top_local:
        if len(results) >= k:
            break
        gi = candidate_indices[local_i]
        q = g["questions"][gi]
        content = q.get("content","")
        if content.strip() == query.strip():
            continue
        choices = q.get("choices") or []
        ans_raw = q.get("ans", -1)
        try:
            ans_idx = int(ans_raw)
        except:
            ans_idx = -1
        results.append({
            "rank": len(results)+1,
            "content": content,
            "choices": choices,
            "ans": ans_idx,
            "ans_text": choices[ans_idx] if choices and 0 <= ans_idx < len(choices) else "",
            "origin": q.get("origin",""),
            "score": round(float(scores[local_i]), 4),
            "kp_ids": q.get("kp_ids",[]),
        })

    return ok({
        "results": results,
        "query": query,
        "k": k,
        "matched_kps": top_kp_names,
        "candidate_count": len(candidate_indices),
        "elapsed_ms": int((time.time()-t0)*1000)
    })

if __name__ == "__main__":
    initialize()
    app.run(host="0.0.0.0", port=6006, debug=False)

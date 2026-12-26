import json, time, os, re, sys, math
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter
import torch
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer
import faiss
from openai import OpenAI

ROOT       = Path("/root/autodl-tmp/project")
SPLITS_DIR = ROOT / "data/splits"
KP_PATH    = ROOT / "kp_dataset/kp_ALL.jsonl"
CFG_PATH   = ROOT / "src/bert_finetune/config.yaml"
MODEL_PT   = ROOT / "experiment/bert_finetune/best_model.pt"
RESULT_DIR = ROOT / "experiment/bert_finetune"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src/bert_finetune"))
sys.path.insert(0, str(ROOT / "src"))

SBERT_MODEL         = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEEPSEEK_KEY        = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL      = "deepseek-chat"
KP_VERIFY_THRESHOLD = 0.3
LLM_GEN_PER_Q       = 5
BETA                = 0.4

STOPWORDS = set("的了是在有和与或也都被将从对为以及其这那之中上下年月日时后前来去到于而但如可不又各会由把让使通过因为所以虽然但是然而因此并且并一二三四五六七八九十百千万亿第次个种些等们它他她我你您哪什么怎么如何为什么哪里谁何时".split())

def tokenize(text):
    if not text: return []
    text = re.sub(r'[^\u4e00-\u9fff0-9a-zA-Z]', ' ', text)
    tokens = []
    for part in text.split():
        if not part: continue
        for seg in re.findall(r'[\u4e00-\u9fff]+', part):
            for i in range(len(seg)-1): tokens.append(seg[i:i+2])
            for i in range(len(seg)-2): tokens.append(seg[i:i+3])
            tokens.extend(list(seg))
        tokens.extend(re.findall(r'[0-9]+', part))
    return [t for t in tokens if t not in STOPWORDS and not (len(t)==1 and '\u4e00'<=t<='\u9fff')]

class BM25:
    def __init__(self, corpus, k1=0.5, b=0.75):
        self.k1=k1; self.b=b; self.corpus=corpus; self.N=len(corpus)
        self.avgdl = sum(len(d) for d in corpus)/max(self.N,1)
        self.df={}
        for doc in corpus:
            for t in set(doc): self.df[t]=self.df.get(t,0)+1
        self.idf={t:math.log((self.N-df+0.5)/(df+0.5)+1) for t,df in self.df.items()}
    def get_scores(self, query):
        scores=[]
        for doc in self.corpus:
            dl=len(doc); tf_map=Counter(doc); s=0.0
            for t in query:
                if t not in self.idf: continue
                tf=tf_map.get(t,0)
                s+=self.idf[t]*tf*(self.k1+1)/(tf+self.k1*(1-self.b+self.b*dl/self.avgdl))
            scores.append(s)
        return np.array(scores)

def load_questions(split):
    qs=[]
    with open(SPLITS_DIR/f"questions_{split}.jsonl",encoding="utf-8") as f:
        for line in f: qs.append(json.loads(line))
    return qs

def load_kps():
    kps={}
    with open(KP_PATH,encoding="utf-8") as f:
        for line in f:
            kp=json.loads(line); kps[kp["kp_id"]]=kp
    return kps

def q2text(q): return q.get("content","")[:256]

def kp_jaccard(a,b):
    if not a or not b: return 0.0
    return len(a&b)/len(a|b)

def compute_metrics(results,k_list=[1,3,5]):
    metrics={}; n=len(results)
    for k in k_list:
        hits=sum(1 for r in results if r["hit_at_k"].get(k,False))
        metrics[f"Recall@{k}"]=round(hits/n,4)
    ndcg=[]
    for r in results:
        ret=r["retrieved_ids"][:5]; rel=set(r["relevant_ids"])
        dcg=sum(1/np.log2(i+2) for i,qid in enumerate(ret) if qid in rel)
        idcg=sum(1/np.log2(i+2) for i in range(min(len(rel),5)))
        ndcg.append(dcg/idcg if idcg>0 else 0.0)
    metrics["NDCG@5"]=round(float(np.mean(ndcg)),4)
    mrr=[]
    for r in results:
        rel=set(r["relevant_ids"]); rr=0.0
        for i,qid in enumerate(r["retrieved_ids"][:10]):
            if qid in rel: rr=1/(i+1); break
        mrr.append(rr)
    metrics["MRR"]=round(float(np.mean(mrr)),4)
    return metrics

def make_result(tid,rel,ret):
    rs=set(rel)
    return {"tid":tid,"relevant_ids":rel,"retrieved_ids":ret,
            "hit_at_k":{k:any(r in rs for r in ret[:k]) for k in [1,3,5]}}

class FusionPredictor:
    def __init__(self, cfg_path, model_pt, kp_path, alpha=0.3):
        import yaml
        from dataset import load_kp_index, KPDataset
        from model import MacBERTKPClassifier
        from torch.utils.data import DataLoader
        self.alpha=alpha; self.KPDataset=KPDataset; self.DataLoader=DataLoader
        with open(cfg_path) as f: cfg=yaml.safe_load(f)
        self.cfg=cfg
        self.kp_ids,self.kp2idx=load_kp_index(kp_path)
        self.idx2kp={v:k for k,v in self.kp2idx.items()}
        self.n_kp=len(self.kp_ids)
        device_str="cuda" if torch.cuda.is_available() else "cpu"
        self.device=torch.device(device_str)
        model_name=cfg["model"]["name_or_path"]
        self.tokenizer=AutoTokenizer.from_pretrained(model_name)
        self.model=MacBERTKPClassifier(model_name,self.n_kp,cfg["model"].get("dropout", 0.1))
        ckpt=torch.load(model_pt,map_location=self.device)
        state=ckpt.get("model_state_dict",ckpt)
        self.model.load_state_dict(state,strict=False)
        self.model.to(self.device); self.model.eval()
        kp_map=load_kps()
        corpus=[]
        for kid in self.kp_ids:
            kp=kp_map.get(kid,{})
            text=kp.get("name","")+" "+kp.get("summary","")+" "+" ".join(kp.get("keywords",[]))
            corpus.append(tokenize(text))
        self.bm25=BM25(corpus)
        print(f"  融合模型加载完成 alpha={alpha} KP数={self.n_kp} device={device_str}")

    def predict_topk(self, questions, top_k=3):
        max_len=self.cfg["model"]["max_length"]
        ds=self.KPDataset(questions,self.kp2idx,self.tokenizer,max_len,"test")
        loader=self.DataLoader(ds,batch_size=32,shuffle=False,num_workers=0)
        all_probs=[]
        with torch.no_grad():
            for batch in loader:
                out=self.model(batch["input_ids"].to(self.device),
                               batch["attention_mask"].to(self.device))
                all_probs.append(out["probs"].cpu().numpy())
        bert_probs=np.vstack(all_probs)
        bm25_scores=np.zeros_like(bert_probs)
        for i,q in enumerate(questions):
            scores=self.bm25.get_scores(tokenize(q.get("content","")))
            mn,mx=scores.min(),scores.max()
            bm25_scores[i]=(scores-mn)/(mx-mn+1e-9)
        bert_norm=(bert_probs-bert_probs.min(1,keepdims=True))/(bert_probs.max(1,keepdims=True)-bert_probs.min(1,keepdims=True)+1e-9)
        fused=self.alpha*bert_norm+(1-self.alpha)*bm25_scores
        results=[]
        for i in range(len(questions)):
            ranked=np.argsort(-fused[i])[:top_k]
            results.append([self.idx2kp[j] for j in ranked])
        return results

def llm_generate_questions(query_q, kp_map, client, n=5):
    kp_names=[kp_map[k]["name"] for k in query_q.get("kp_ids",[]) if k in kp_map]
    kp_descs=[]
    for k in query_q.get("kp_ids",[]):
        if k in kp_map:
            kp=kp_map[k]
            desc=kp.get("summary","") or kp.get("name","")
            kp_descs.append(f"【{kp['name']}】{desc[:80]}")
    kp_str="、".join(kp_names)
    kp_detail="\n".join(kp_descs)
    prompt=f"""你是一位初中历史命题教师。请根据以下知识点，参考原题风格，生成{n}道不同的相似选择题（只需题干）。
要求：考查相同知识点、难度相当、材料或角度不同、不与原题重复。

【考查知识点】{kp_str}
【知识点说明】
{kp_detail}
【参考原题】{query_q['content'][:200]}

请严格按以下格式输出：
1. 题干内容
2. 题干内容
3. 题干内容
4. 题干内容
5. 题干内容"""
    try:
        resp=client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role":"user","content":prompt}],
            temperature=0.7,max_tokens=600)
        text=resp.choices[0].message.content.strip()
        lines=[]
        for line in text.split("\n"):
            line=line.strip()
            m=re.match(r'^[\d]+[\.、。\)）]\s*(.+)',line)
            if m:
                content=m.group(1).strip()
                if len(content)>15: lines.append(content)
        return lines[:n]
    except Exception as e:
        print(f"    LLM生成失败:{e}"); return []

def llm_rerank(query_q, candidates, kp_map, client, top_k=5):
    if not candidates: return []
    cands=candidates[:10]
    kp_names=[kp_map[k]["name"] for k in query_q.get("kp_ids",[]) if k in kp_map]
    kp_str="、".join(kp_names) if kp_names else "未知"
    cand_texts=[f"候选题{i+1}(ID:{c['tid']})：{str(c.get('content',''))[:120]}" for i,c in enumerate(cands)]
    prompt=f"""你是初中历史教师，为原题找最相似练习题。
【原题】{query_q['content'][:200]}
【知识点】{kp_str}
【候选题】
{"\n".join(cand_texts)}
判断标准：相同知识点、难度相当、可互相替换。
只输出ID列表，格式：[ID1,ID2,ID3]，不要其他内容。"""
    try:
        resp=client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role":"user","content":prompt}],
            temperature=0.1,max_tokens=80)
        text=resp.choices[0].message.content.strip()
        ids=[int(x) for x in re.findall(r'\d+',text)]
        valid={c["tid"] for c in cands}
        reranked=[i for i in ids if i in valid]
        seen=set(reranked)
        for c in cands:
            if c["tid"] not in seen: reranked.append(c["tid"])
        return reranked[:top_k]
    except Exception as e:
        print(f"    LLM重排序失败:{e}"); return [c["tid"] for c in cands[:top_k]]

def run_exp6():
    print("="*62)
    print("Exp6: 相似题推荐实验（四阶段对比）")
    print("="*62)
    print("\n[1/7] 加载数据...")
    train_qs=load_questions("train"); dev_qs=load_questions("dev"); test_qs=load_questions("test")
    all_qs=train_qs+dev_qs+test_qs; kp_map=load_kps()
    all_tids=[q["tid"] for q in all_qs]
    all_kp_ids=[set(q.get("kp_ids",[])) for q in all_qs]
    tid2idx={tid:i for i,tid in enumerate(all_tids)}
    tid2q={q["tid"]:q for q in all_qs}
    print(f"  全部题目:{len(all_qs)}  测试集:{len(test_qs)}")

    print("\n[2/7] 加载SBERT...")
    os.environ["HF_ENDPOINT"]="https://hf-mirror.com"
    sbert=SentenceTransformer(SBERT_MODEL)
    print("[3/7] 编码题目...")
    all_emb=sbert.encode([q2text(q) for q in all_qs],batch_size=64,show_progress_bar=True,
                          convert_to_numpy=True,normalize_embeddings=True)
    print(f"  维度:{all_emb.shape}")
    index=faiss.IndexFlatIP(all_emb.shape[1]); index.add(all_emb)

    print("\n[4/7] 加载融合模型...")
    fusion=FusionPredictor(CFG_PATH,MODEL_PT,KP_PATH,alpha=0.3)

    print("\n[5/7] 初始化DeepSeek...")
    client=OpenAI(api_key=DEEPSEEK_KEY,base_url="https://api.deepseek.com")

    def get_relevant(q):
        tid=q["tid"]; kp_set=set(q.get("kp_ids",[]))
        return [all_tids[i] for i,kps in enumerate(all_kp_ids) if all_tids[i]!=tid and kp_set&kps]

    print("\n[6/7] 开始评估...\n")

    # Exp6a
    print("--- Exp6a: 纯SBERT ---")
    res6a=[]
    for q in test_qs:
        tid=q["tid"]; q_idx=tid2idx[tid]; rel=get_relevant(q)
        if not rel: continue
        _,idxs=index.search(all_emb[q_idx:q_idx+1],21)
        ret=[all_tids[i] for i in idxs[0] if all_tids[i]!=tid][:10]
        res6a.append(make_result(tid,rel,ret))
    m6a=compute_metrics(res6a)
    print(f"  n={len(res6a)}"); [print(f"  {k}:{v}") for k,v in m6a.items()]

    # Exp6b
    print("\n--- Exp6b: KP加权+SBERT融合 ---")
    res6b=[]
    for q in test_qs:
        tid=q["tid"]; kp_set=set(q.get("kp_ids",[])); q_idx=tid2idx[tid]
        rel=get_relevant(q)
        if not rel: continue
        sbert_s=(all_emb@all_emb[q_idx]).flatten()
        kp_s=np.array([kp_jaccard(kp_set,all_kp_ids[i]) for i in range(len(all_qs))])
        fused=BETA*kp_s+(1-BETA)*sbert_s; fused[q_idx]=-1
        ranked=np.argsort(-fused)
        ret=[all_tids[i] for i in ranked[:10]]
        res6b.append(make_result(tid,rel,ret))
    m6b=compute_metrics(res6b)
    print(f"  n={len(res6b)}"); [print(f"  {k}:{v}") for k,v in m6b.items()]

    # Exp6c
    print(f"\n--- Exp6c: LLM出题+融合模型KP验证+SBERT ---")
    res6c=[]; gen_total=0; pass_total=0
    for i,q in enumerate(test_qs):
        tid=q["tid"]; kp_set=set(q.get("kp_ids",[])); q_idx=tid2idx[tid]
        rel=get_relevant(q)
        if not rel: continue
        gen_texts=llm_generate_questions(q,kp_map,client,n=LLM_GEN_PER_Q)
        gen_total+=len(gen_texts); time.sleep(0.5)
        verified=[]
        if gen_texts:
            gen_qs=[{"tid":-999-j,"content":t,"kp_ids":[]} for j,t in enumerate(gen_texts)]
            pred_kps=fusion.predict_topk(gen_qs,top_k=3)
            for gt,pkps in zip(gen_texts,pred_kps):
                if kp_jaccard(kp_set,set(pkps))>=KP_VERIFY_THRESHOLD:
                    verified.append(gt); pass_total+=1
        gen_cands=[]
        if verified:
            gen_embs=sbert.encode(verified,convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False)
            avg_emb=gen_embs.mean(axis=0,keepdims=True)
            avg_emb=avg_emb/(np.linalg.norm(avg_emb)+1e-9)
            sims=(all_emb@avg_emb.T).flatten(); sims[q_idx]=-1
            ranked=np.argsort(-sims)
            gen_cands=[all_tids[j] for j in ranked[:10] if all_tids[j]!=tid]
        if not gen_cands:
            _,idxs=index.search(all_emb[q_idx:q_idx+1],21)
            gen_cands=[all_tids[j] for j in idxs[0] if all_tids[j]!=tid][:10]
        res6c.append(make_result(tid,rel,gen_cands[:10]))
        if (i+1)%10==0: print(f"  进度:{i+1}/{len(test_qs)} 生成:{gen_total} 通过:{pass_total}")
    m6c=compute_metrics(res6c)
    print(f"  n={len(res6c)} 生成:{gen_total} 通过:{pass_total} 通过率:{pass_total/(gen_total+1e-9):.1%}")
    [print(f"  {k}:{v}") for k,v in m6c.items()]

    # Exp6d
    print("\n--- Exp6d: 完整系统（融合候选+LLM重排序）---")
    b_ret={r["tid"]:r["retrieved_ids"] for r in res6b}
    c_ret={r["tid"]:r["retrieved_ids"] for r in res6c}
    res6d=[]; llm_n=0
    for i,q in enumerate(test_qs):
        tid=q["tid"]; rel=get_relevant(q)
        if not rel: continue
        merged=[]; seen=set()
        for t in b_ret.get(tid,[])+c_ret.get(tid,[]):
            if t not in seen and t!=tid: merged.append(t); seen.add(t)
        merged=merged[:15]
        cand_qs=[tid2q[t] for t in merged if t in tid2q]
        reranked=llm_rerank(q,cand_qs,kp_map,client,top_k=5); llm_n+=1
        seen2=set(reranked)
        for t in merged:
            if len(reranked)>=10: break
            if t not in seen2: reranked.append(t); seen2.add(t)
        res6d.append(make_result(tid,rel,reranked))
        if (i+1)%10==0: print(f"  进度:{i+1}/{len(test_qs)} LLM:{llm_n}次")
        time.sleep(0.3)
    m6d=compute_metrics(res6d)
    print(f"  n={len(res6d)} LLM:{llm_n}次"); [print(f"  {k}:{v}") for k,v in m6d.items()]

    print("\n"+"="*68)
    print(f"{'方法':<38} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'NDCG@5':>8} {'MRR':>6}")
    print("-"*68)
    for name,m in [("Exp6a 纯SBERT",m6a),("Exp6b KP加权+SBERT",m6b),
                   ("Exp6c LLM出题+KP验证+SBERT",m6c),("Exp6d 完整系统",m6d)]:
        print(f"{name:<38} {m['Recall@1']:>6} {m['Recall@3']:>6} {m['Recall@5']:>6} {m['NDCG@5']:>8} {m['MRR']:>6}")

    out={"exp6a":{"metrics":m6a,"n":len(res6a)},
         "exp6b":{"metrics":m6b,"n":len(res6b)},
         "exp6c":{"metrics":m6c,"n":len(res6c),"gen_total":gen_total,"pass_total":pass_total},
         "exp6d":{"metrics":m6d,"n":len(res6d),"llm_calls":llm_n},
         "config":{"kp_verify_threshold":KP_VERIFY_THRESHOLD,"llm_gen_per_q":LLM_GEN_PER_Q,"beta":BETA,"alpha":0.3}}
    out_path=RESULT_DIR/"exp6_similar_questions_results.json"
    with open(out_path,"w",encoding="utf-8") as f:
        json.dump(out,f,ensure_ascii=False,indent=2)
    print(f"\n结果已保存:{out_path}")
    return out

if __name__=="__main__":
    run_exp6()

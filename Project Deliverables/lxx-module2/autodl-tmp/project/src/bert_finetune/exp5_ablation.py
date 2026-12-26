import json, sys, math
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import yaml
from transformers import AutoTokenizer
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from dataset import load_kp_index, load_questions, KPDataset
from model import MacBERTKPClassifier
from metrics import evaluate_predictions, probs_to_ranked_ids
from torch.utils.data import DataLoader

# ── BM25工具 ──────────────────────────────────────────────────
STOPWORDS = set("的了是在有和与或也都被将从对为以及其这那之中上下年月日时后前来去到于而但如可不又各会由把让使通过因为所以虽然但是然而因此并且并一二三四五六七八九十百千万亿第次个种些等们它他她我你您哪什么怎么如何为什么哪里谁何时".split())

def tokenize(text):
    import re
    if not text: return []
    text = re.sub(r'[^\u4e00-\u9fff0-9a-zA-Z]', ' ', text)
    tokens = []
    for part in text.split():
        if not part: continue
        import re as _re
        for seg in _re.findall(r'[\u4e00-\u9fff]+', part):
            for i in range(len(seg)-1): tokens.append(seg[i:i+2])
            for i in range(len(seg)-2): tokens.append(seg[i:i+3])
            tokens.extend(list(seg))
        tokens.extend(_re.findall(r'[0-9]+', part))
    return [t for t in tokens if t not in STOPWORDS and not (len(t)==1 and '\u4e00'<=t<='\u9fff')]

class BM25:
    def __init__(self, corpus, k1=0.5, b=0.75):
        self.k1=k1; self.b=b; self.corpus=corpus; self.N=len(corpus)
        self.avgdl = sum(len(d) for d in corpus)/max(self.N,1)
        self.df={}
        for doc in corpus:
            for t in set(doc): self.df[t]=self.df.get(t,0)+1
        self.idf={t: math.log((self.N-df+0.5)/(df+0.5)+1) for t,df in self.df.items()}
    def get_scores(self, query):
        scores=[]
        for i,doc in enumerate(self.corpus):
            dl=len(doc); tf_map=Counter(doc); s=0.0
            for t in query:
                if t not in self.idf: continue
                tf=tf_map.get(t,0)
                s+=self.idf[t]*tf*(self.k1+1)/(tf+self.k1*(1-self.b+self.b*dl/self.avgdl))
            scores.append(s)
        return np.array(scores)

def build_kp_corpus(kp_ids, kp_path):
    kp_map={}
    with open(kp_path, encoding="utf-8") as f:
        for line in f:
            kp=json.loads(line)
            kp_map[kp["kp_id"]]=kp
    corpus=[]
    for kid in kp_ids:
        kp=kp_map.get(kid,{})
        text = kp.get("name","") + " " + kp.get("summary","") + " " + " ".join(kp.get("keywords",[]))
        corpus.append(tokenize(text))
    return corpus

def get_bert_probs(model, dataloader, device):
    model.eval()
    all_probs, all_golds = [], []
    with torch.no_grad():
        for batch in dataloader:
            out = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch.get("token_type_ids", torch.zeros(1)).to(device) if "token_type_ids" in batch else None,
            )
            all_probs.append(out["probs"].cpu().numpy())
            import json as _j
            for g in batch["_gold_str"]: all_golds.append(_j.loads(g))
    return np.vstack(all_probs), all_golds

def run_ablation(cfg, model, tokenizer, kp_ids, device):
    root = Path(cfg["root_dir"])
    test_qs = load_questions(str(root / cfg["data"]["test"]))
    kp_path = str(root / cfg["data"]["kp"])
    _, kp2idx = load_kp_index(kp_path)
    test_ds = KPDataset(test_qs, kp2idx, tokenizer, cfg["model"]["max_length"], "test")
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    print("计算MacBERT概率...")
    bert_probs, golds = get_bert_probs(model, test_loader, device)
    # 归一化
    bert_norm = (bert_probs - bert_probs.min(1,keepdims=True)) / \
                (bert_probs.max(1,keepdims=True) - bert_probs.min(1,keepdims=True) + 1e-9)
    print("构建BM25语料库...")
    kp_corpus = build_kp_corpus(kp_ids, kp_path)
    bm25 = BM25(kp_corpus)
    print("计算BM25分数...")
    bm25_scores = np.zeros_like(bert_norm)
    for i, q in enumerate(test_qs):
        qtoks = tokenize(q["content"])
        scores = bm25.get_scores(qtoks)
        mn, mx = scores.min(), scores.max()
        bm25_scores[i] = (scores-mn)/(mx-mn+1e-9)
    results = {}
    print("\n消融实验结果:")
    print(f"{'模型':<25} {'Hit@1':>8} {'Hit@3':>8} {'Hit@5':>8} {'NDCG@5':>8} {'MRR':>8}")
    print("-"*65)
    configs = [
        ("MacBERT-only",     1.0, 0.0),
        ("BM25-only",        0.0, 1.0),
        ("Fusion α=0.3",     0.3, 0.7),
        ("Fusion α=0.5",     0.5, 0.5),
        ("Fusion α=0.7",     0.7, 0.3),
        ("Fusion α=0.8",     0.8, 0.2),
        ("Fusion α=0.9",     0.9, 0.1),
    ]
    for name, a, b in configs:
        fused = a*bert_norm + b*bm25_scores
        m = evaluate_predictions(fused, golds, kp_ids, (1,3,5,10))
        results[name] = m
        print(f"  {name:<23} {m['Hit@1']:>8.4f} {m['Hit@3']:>8.4f} {m['Hit@5']:>8.4f} {m['NDCG@5']:>8.4f} {m['MRR']:>8.4f}")
    print("\n[基线对比]")
    baselines = [("TF-IDF",0.5391,0.6435,0.7130,0.6087,0.6153),
                 ("BM25",0.5217,0.6609,0.6957,0.5945,0.6058),
                 ("双路融合基线",0.5478,0.6522,0.7130,0.6121,0.6215)]
    for name,h1,h3,h5,n5,mrr in baselines:
        print(f"  {name:<23} {h1:>8.4f} {h3:>8.4f} {h5:>8.4f} {n5:>8.4f} {mrr:>8.4f}")
    return results

def main():
    cfg_path = Path(__file__).parent / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg["root_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    kp_ids, kp2idx = load_kp_index(str(root / cfg["data"]["kp"]))
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name_or_path"])
    print("加载最优模型...")
    model = MacBERTKPClassifier(cfg["model"]["name_or_path"], len(kp_ids)).to(device)
    ckpt_path = root / cfg["training"]["output_dir"] / "best_model.pt"
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"加载权重: {ckpt_path}")
    results = run_ablation(cfg, model, tokenizer, kp_ids, device)
    out_path = root / cfg["training"]["output_dir"] / "exp5_ablation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 消融实验结果已保存: {out_path}")

if __name__ == "__main__":
    main()

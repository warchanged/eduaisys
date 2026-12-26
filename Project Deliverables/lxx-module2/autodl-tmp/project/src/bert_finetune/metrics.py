import math
import numpy as np
import torch

def probs_to_ranked_ids(probs, kp_ids):
    ranked_idx = np.argsort(-probs)
    return [kp_ids[i] for i in ranked_idx]

def precision_at_k(pred, gold, k):
    if not gold: return 0.0
    return sum(1 for p in pred[:k] if p in gold) / k

def recall_at_k(pred, gold, k):
    if not gold: return 0.0
    return sum(1 for p in pred[:k] if p in gold) / len(gold)

def hit_at_k(pred, gold, k):
    return float(any(p in gold for p in pred[:k]))

def ndcg_at_k(pred, gold, k):
    gold_set = set(gold)
    dcg  = sum((1.0 / math.log2(i+2)) for i, p in enumerate(pred[:k]) if p in gold_set)
    idcg = sum((1.0 / math.log2(i+2)) for i in range(min(len(gold), k)))
    return dcg / idcg if idcg > 0 else 0.0

def mrr(pred, gold):
    gold_set = set(gold)
    for i, p in enumerate(pred):
        if p in gold_set:
            return 1.0 / (i + 1)
    return 0.0

def evaluate_predictions(all_probs, all_golds, kp_ids, ks=(1,3,5,10)):
    results = {f"Hit@{k}": [] for k in ks}
    results.update({f"NDCG@{k}": [] for k in ks})
    results.update({f"P@{k}": [] for k in ks})
    results.update({f"R@{k}": [] for k in ks})
    results["MRR"] = []
    for probs_i, gold_i in zip(all_probs, all_golds):
        ranked = probs_to_ranked_ids(probs_i, kp_ids)
        for k in ks:
            results[f"Hit@{k}"].append(hit_at_k(ranked, gold_i, k))
            results[f"NDCG@{k}"].append(ndcg_at_k(ranked, gold_i, k))
            results[f"P@{k}"].append(precision_at_k(ranked, gold_i, k))
            results[f"R@{k}"].append(recall_at_k(ranked, gold_i, k))
        results["MRR"].append(mrr(ranked, gold_i))
    return {k: round(float(np.mean(v)), 4) for k, v in results.items()}

def collect_predictions(model, dataloader, kp_ids, device):
    model.eval()
    all_probs, all_golds = [], []
    with torch.no_grad():
        for batch in dataloader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            probs = out["probs"].cpu().numpy()
            all_probs.append(probs)
            import json as _j
            for gold_str in batch["_gold_str"]:
                all_golds.append(_j.loads(gold_str))
    all_probs = np.vstack(all_probs)
    return all_probs, all_golds

import json, math, os, random, time, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
import yaml
from transformers import AutoTokenizer, get_scheduler
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from dataset import build_dataloaders
from model   import MacBERTKPClassifier
from metrics import collect_predictions, evaluate_predictions, probs_to_ranked_ids

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def format_metrics(m):
    keys = ["Hit@1","Hit@3","Hit@5","NDCG@5","MRR"]
    return "  ".join(f"{k}={m.get(k,0):.4f}" for k in keys if k in m)

def save_checkpoint(model, optimizer, epoch, metrics, path):
    torch.save({"epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "metrics": metrics}, path)

def train_one_epoch(model, loader, optimizer, scheduler, device, grad_accum, max_grad_norm):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    for step, batch in enumerate(loader):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)
        labels = batch["labels"].to(device)
        out  = model(input_ids, attention_mask, token_type_ids, labels)
        loss = out["loss"] / grad_accum
        loss.backward()
        total_loss += out["loss"].item()
        if (step + 1) % grad_accum == 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        if (step + 1) % 20 == 0:
            avg = total_loss / (step + 1)
            lr  = optimizer.param_groups[0]["lr"]
            print(f"  [step {step+1}/{len(loader)}] loss={avg:.4f} lr={lr:.2e}", flush=True)
    return total_loss / len(loader)

def main():
    cfg_path = Path(__file__).parent / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg.get("root_dir", "/root/autodl-tmp/project"))
    cfg["root_dir"] = str(root)
    tr = cfg["training"]
    set_seed(tr["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"MacBERT KP溯源微调")
    print(f"{'='*60}")
    print(f"设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}GB")
    out_dir = root / tr["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = cfg["model"]["name_or_path"]
    print(f"\n加载Tokenizer: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    train_loader, dev_loader, test_loader, kp_ids, kp2idx = build_dataloaders(cfg, tokenizer)
    num_labels = len(kp_ids)
    print(f"\n加载MacBERT...")
    model = MacBERTKPClassifier(model_path, num_labels, dropout=0.1, pooling="cls").to(device)
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total_params/1e6:.1f}M  可训练: {trainable_params/1e6:.1f}M")
    no_decay = ["bias", "LayerNorm.weight"]
    params = [
        {"params": [p for n,p in model.bert.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": tr["weight_decay"], "lr": tr["learning_rate"]},
        {"params": [p for n,p in model.bert.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0, "lr": tr["learning_rate"]},
        {"params": model.classifier.parameters(),
         "weight_decay": tr["weight_decay"], "lr": tr["learning_rate"] * 5},
    ]
    optimizer = AdamW(params, lr=tr["learning_rate"])
    num_steps    = len(train_loader) * tr["num_epochs"] // tr["grad_accum"]
    warmup_steps = int(num_steps * tr["warmup_ratio"])
    scheduler    = get_scheduler(tr["lr_scheduler"], optimizer=optimizer,
                                 num_warmup_steps=warmup_steps, num_training_steps=num_steps)
    print(f"\n训练步数: {num_steps}  warmup: {warmup_steps}")
    print(f"开始训练 epochs={tr['num_epochs']} batch={tr['batch_size']} lr={tr['learning_rate']}\n")
    best_score, best_epoch = -1.0, 0
    history = []
    metric_key = tr.get("metric_for_best", "Hit@1")
    patience = tr.get("early_stop_patience", 999)
    no_improve = 0
    for epoch in range(1, tr["num_epochs"] + 1):
        t0 = time.time()
        print(f"── Epoch {epoch}/{tr['num_epochs']} ──")
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler,
                                     device, tr["grad_accum"], tr["max_grad_norm"])
        probs, golds = collect_predictions(model, dev_loader, kp_ids, device)
        dev_m = evaluate_predictions(probs, golds, kp_ids, tuple(cfg["eval"]["ks"]))
        elapsed = time.time() - t0
        print(f"  train_loss={train_loss:.4f}  time={elapsed:.0f}s")
        print(f"  Dev: {format_metrics(dev_m)}", flush=True)
        score = dev_m.get(metric_key, 0.0)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(model, optimizer, epoch, dev_m, str(out_dir / "best_model.pt"))
            print(f"  ✅ 新最优 {metric_key}={score:.4f}，已保存")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  早停：连续{patience}轮无提升，停止训练")
                break
        history.append({"epoch": epoch, "train_loss": round(train_loss,4),
                        "dev": dev_m, "time_s": round(elapsed,1)})
    print(f"\n{'='*60}")
    print(f"最优模型: Epoch {best_epoch}  {metric_key}={best_score:.4f}")
    print(f"加载最优权重评测测试集...")
    ckpt = torch.load(str(out_dir / "best_model.pt"), map_location=device)
    model.load_state_dict(ckpt["model"])
    test_probs, test_golds = collect_predictions(model, test_loader, kp_ids, device)
    test_m = evaluate_predictions(test_probs, test_golds, kp_ids, tuple(cfg["eval"]["ks"]))
    print(f"\n[测试集] 最终结果:")
    for k, v in test_m.items():
        print(f"  {k:<10} {v:.4f}")
    print(f"\n[与基线对比]")
    baseline = {"TF-IDF":(0.5391,0.6087,0.6153), "BM25":(0.5217,0.5945,0.6058), "融合":(0.5478,0.6121,0.6215)}
    print(f"  {'模型':<16} {'Hit@1':>8} {'NDCG@5':>8} {'MRR':>8}")
    print(f"  {'-'*42}")
    for name,(h,n,m) in baseline.items():
        print(f"  {name:<16} {h:>8.4f} {n:>8.4f} {m:>8.4f}")
    print(f"  {'MacBERT(ours)':<16} {test_m['Hit@1']:>8.4f} {test_m['NDCG@5']:>8.4f} {test_m['MRR']:>8.4f}")
    predictions_out = []
    for i, (prob, gold) in enumerate(zip(test_probs, test_golds)):
        ranked = probs_to_ranked_ids(prob, kp_ids)
        predictions_out.append({"idx": i, "gold": gold, "pred": ranked[:10],
                                 "top1_prob": float(prob[np.argmax(prob)])})
    result = {
        "experiment": "MacBERT多标签KP溯源",
        "best_epoch": best_epoch,
        "best_dev_score": best_score,
        "history": history,
        "test_metrics": test_m,
        "test_predictions": predictions_out,
    }
    result_path = out_dir / "exp4_macbert_results.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 结果已保存: {result_path}")

if __name__ == "__main__":
    main()

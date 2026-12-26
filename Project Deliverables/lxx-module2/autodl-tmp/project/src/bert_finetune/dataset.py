import json
from pathlib import Path
import torch
from torch.utils.data import Dataset

def load_kp_index(kp_path):
    kp_ids = []
    with open(kp_path, encoding="utf-8") as f:
        for line in f:
            kp_ids.append(json.loads(line)["kp_id"])
    kp2idx = {kid: i for i, kid in enumerate(kp_ids)}
    return kp_ids, kp2idx

def load_questions(path):
    qs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            qs.append(json.loads(line))
    return qs

class KPDataset(Dataset):
    def __init__(self, questions, kp2idx, tokenizer, max_length=128, mode="train"):
        self.questions  = questions
        self.kp2idx     = kp2idx
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.mode       = mode
        self.num_labels = len(kp2idx)

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx):
        q = self.questions[idx]
        encoding = self.tokenizer(
            q["content"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }
        if "token_type_ids" in encoding:
            item["token_type_ids"] = encoding["token_type_ids"].squeeze(0)
        label_vec = torch.zeros(self.num_labels, dtype=torch.float)
        for kid in q.get("kp_ids", []):
            if kid in self.kp2idx:
                label_vec[self.kp2idx[kid]] = 1.0
        item["labels"] = label_vec
        item["_tid"] = q.get("tid", -1)
        # 用固定长度字符串存gold_ids，避免collate报错
        item["_gold_str"] = json.dumps(q.get("kp_ids", []), ensure_ascii=False)
        return item

def build_dataloaders(cfg, tokenizer):
    from torch.utils.data import DataLoader
    root = Path(cfg.get("root_dir", "."))
    kp_ids, kp2idx = load_kp_index(str(root / cfg["data"]["kp"]))
    train_qs = load_questions(str(root / cfg["data"]["train"]))
    dev_qs   = load_questions(str(root / cfg["data"]["dev"]))
    test_qs  = load_questions(str(root / cfg["data"]["test"]))
    max_len    = cfg["model"]["max_length"]
    batch_size = cfg["training"]["batch_size"]
    eval_bs    = cfg["eval"].get("batch_size", 32)
    train_ds = KPDataset(train_qs, kp2idx, tokenizer, max_len, "train")
    dev_ds   = KPDataset(dev_qs,   kp2idx, tokenizer, max_len, "dev")
    test_ds  = KPDataset(test_qs,  kp2idx, tokenizer, max_len, "test")
    train_loader = DataLoader(train_ds, batch_size=batch_size,   shuffle=True,  num_workers=0)
    dev_loader   = DataLoader(dev_ds,   batch_size=eval_bs,      shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=eval_bs,      shuffle=False, num_workers=0)
    print(f"[Dataset] train={len(train_ds)} dev={len(dev_ds)} test={len(test_ds)} num_labels={len(kp_ids)}")
    return train_loader, dev_loader, test_loader, kp_ids, kp2idx

import torch
import torch.nn as nn
from transformers import AutoModel

class MacBERTKPClassifier(nn.Module):
    def __init__(self, model_name_or_path, num_labels, dropout=0.1, pooling="cls", freeze_layers=0):
        super().__init__()
        self.num_labels = num_labels
        self.pooling    = pooling
        self.bert   = AutoModel.from_pretrained(model_name_or_path)
        hidden_size = self.bert.config.hidden_size
        if freeze_layers > 0:
            modules_to_freeze = [self.bert.embeddings]
            if hasattr(self.bert, "encoder"):
                modules_to_freeze += list(self.bert.encoder.layer[:freeze_layers])
            for m in modules_to_freeze:
                for p in m.parameters():
                    p.requires_grad = False
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        if self.pooling == "cls":
            pooled = outputs.last_hidden_state[:, 0, :]
        else:
            mask   = attention_mask.unsqueeze(-1).float()
            pooled = (outputs.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        probs  = torch.sigmoid(logits)
        result = {"logits": logits, "probs": probs}
        if labels is not None:
            loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
            result["loss"] = loss_fn(logits, labels)
        return result

    def get_embeddings(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        return outputs.last_hidden_state[:, 0, :]

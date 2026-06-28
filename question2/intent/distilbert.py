import json
import logging
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common.io import read_jsonl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("distilbert")

TRAIN_TRIPLES = "data/multiwoz_train.jsonl"
MODEL_DIR = Path("models/distilbert_intent")
BASE_MODEL = "distilbert-base-uncased"
MAX_LEN = 48
BATCH = 32
EPOCHS = 3
LR = 5e-5
SEED = 42
OOS_THRESHOLD = 0.5
MAX_PER_CLASS = 1500
LOG_EVERY = 50

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class IntentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.enc = tokenizer(texts, truncation=True, padding="max_length",
                             max_length=MAX_LEN, return_tensors="pt")
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": self.enc["input_ids"][i],
            "attention_mask": self.enc["attention_mask"][i],
            "label": self.labels[i],
        }


def load_unique():
    rows = read_jsonl(TRAIN_TRIPLES)
    seen = {}
    for r in rows:
        msg = r["user_message"].strip()
        if len(msg) >= 10:
            seen[msg] = r["intent_label"]
    by_label = defaultdict(list)
    for msg, lab in seen.items():
        by_label[lab].append(msg)
    pairs = []
    for lab, msgs in by_label.items():
        random.shuffle(msgs)
        for msg in msgs[:MAX_PER_CLASS]:
            pairs.append((msg, lab))
        log.info("%-12s kept %d", lab, min(len(msgs), MAX_PER_CLASS))
    return pairs


def train():
    random.seed(SEED)
    torch.manual_seed(SEED)

    pairs = load_unique()
    random.shuffle(pairs)
    labels_sorted = sorted({lab for _, lab in pairs})
    label2id = {lab: i for i, lab in enumerate(labels_sorted)}
    id2label = {i: lab for lab, i in label2id.items()}

    texts = [m for m, _ in pairs]
    ids = [label2id[lab] for _, lab in pairs]
    cut = int(0.8 * len(texts))
    log.info("device=%s unique=%d train=%d val=%d classes=%d",
             DEVICE, len(texts), cut, len(texts) - cut, len(labels_sorted))

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    train_ds = IntentDataset(texts[:cut], ids[:cut], tokenizer)
    val_ds = IntentDataset(texts[cut:], ids[cut:], tokenizer)
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(labels_sorted), id2label=id2label, label2id=label2id
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for step, batch in enumerate(train_dl, 1):
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
                labels=batch["label"].to(DEVICE),
            )
            out.loss.backward()
            optimizer.step()
            total += out.loss.item()
            if step % LOG_EVERY == 0:
                log.info("epoch %d step %d/%d loss=%.4f", epoch, step, len(train_dl), total / step)
        log.info("epoch %d done train_loss=%.4f", epoch, total / len(train_dl))

    model.eval()
    correct = seen = 0
    with torch.no_grad():
        for batch in val_dl:
            logits = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
            ).logits
            preds = logits.argmax(-1).cpu()
            correct += (preds == batch["label"]).sum().item()
            seen += len(preds)
    log.info("internal val accuracy: %.4f", correct / seen)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    (MODEL_DIR / "labels.json").write_text(json.dumps(id2label))
    log.info("saved model -> %s", MODEL_DIR)


_model = None
_tokenizer = None
_id2label = None


def _load():
    global _model, _tokenizer, _id2label
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
        _model.eval()
        raw = json.loads((MODEL_DIR / "labels.json").read_text())
        _id2label = {int(k): v for k, v in raw.items()}


def predict(message):
    import time
    _load()
    start = time.perf_counter()
    enc = _tokenizer(message, truncation=True, padding="max_length",
                     max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        probs = _model(**enc).logits.softmax(-1)[0]
    conf, idx = probs.max(-1)
    elapsed = time.perf_counter() - start
    label = _id2label[int(idx)] if conf.item() >= OOS_THRESHOLD else "out_of_scope"
    return label, elapsed


if __name__ == "__main__":
    train()

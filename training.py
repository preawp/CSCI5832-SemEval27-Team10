""" finetuning xlm-roberta base"""
import numpy as np
import pandas as pd
import torch
from split_data import load_splits
from datasets import Dataset
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments,
                          set_seed)

model = "xlm-roberta-base"

tok = AutoTokenizer.from_pretrained(model)
SEED = 42
#roberta has a limit of 512 token, using 256 for now for faster training.
max_length = 256

train, val, fa_dev = load_splits()

lengths = [len(tok(c)["input_ids"]) for c in train["yt_comment"]]
print("Comments longer than", max_length, "tokens:", sum(l > max_length for l in lengths))

def to_ds(df):
    ds = Dataset.from_pandas(df[["yt_comment", "yt_title", "label"]], preserve_index=False)
    def prep(b):
        enc = tok(b["yt_comment"], b["yt_title"], truncation=True, max_length=max_length)
        enc["labels"] = b["label"]
        return enc

    return ds.map(prep, batched=True, remove_columns=ds.column_names)


train_ds, val_ds, fa_ds = to_ds(train), to_ds(val), to_ds(fa_dev)


def metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    return {"f1": f1_score(p.label_ids, preds, average="macro")}


model = AutoModelForSequenceClassification.from_pretrained(model, num_labels=2)

args = TrainingArguments(
    output_dir="out",
    learning_rate=2e-5,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    eval_strategy="epoch",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tok,
)

print("GPU:", torch.cuda.is_available() and torch.cuda.get_device_name(0))
trainer.train()


def macro_f1(ds):
    out = trainer.predict(ds)
    preds = np.argmax(out.predictions, axis=1)
    return f1_score(out.label_ids, preds, average="macro"), preds


print("\n===== RESULTS (macro-F1) =====")
for lang in ["EN", "IT", "NL"]:
    idx = val.index[val["lang"] == lang].tolist()
    score, _ = macro_f1(val_ds.select(idx))
    print(f"{lang}: {score:.4f}")

score, _ = macro_f1(fa_ds)
print(f"FA: {score:.4f}")

overall, _ = macro_f1(val_ds)
print(f"Overall (EN+IT+NL): {overall:.4f}")

trainer.save_model("my-xlmr-stereotype")
tok.save_pretrained("my-xlmr-stereotype")
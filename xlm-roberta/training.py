""" finetuning xlm-roberta base"""
import numpy as np
import pandas as pd
import torch
from split_data import load_splits
from task_a_evaluation import evaluate_task_a_macro_f1
from sklearn.metrics import classification_report, confusion_matrix
from datasets import Dataset
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments,
                          set_seed)

model_name = "xlm-roberta-base"

tok = AutoTokenizer.from_pretrained(model_name)
SEED = 42
#roberta has a limit of 512 token, using 256 for now for faster training
max_length = 512

train, val, fa_dev = load_splits()

#the competition F1 function expects yes/no words instead of 1/0
def to_words(numbers):
    return ["yes" if int(n) == 1 else "no" for n in numbers]

#checking how many comments are longer than max_length to see how many will be truncated
lengths = [len(tok(c)["input_ids"]) for c in train["yt_comment"]]
print("Comments longer than", max_length, "tokens:", sum(l > max_length for l in lengths))

def to_ds(df):
    ds = Dataset.from_pandas(df[["yt_comment", "yt_title", "label"]], preserve_index=False)
    def prep(b):
        #comment and video title are fed in together
        enc = tok(b["yt_comment"], b["yt_title"], truncation=True, max_length=max_length)
        enc["labels"] = b["label"]
        return enc

    return ds.map(prep, batched=True, remove_columns=ds.column_names)


train_ds, val_ds, fa_ds = to_ds(train), to_ds(val), to_ds(fa_dev)

# computes macro-F1 on the validation set after each epoch
def metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    return {"f1": evaluate_task_a_macro_f1(to_words(p.label_ids), to_words(preds))}


model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

args = TrainingArguments(
    output_dir="out",
    learning_rate=2e-05,
    num_train_epochs=8,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    per_device_eval_batch_size=32,
    warmup_steps=0.1,
    weight_decay=0.01,
    fp16=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tok,
    compute_metrics=metrics,
)

print("GPU:", torch.cuda.is_available() and torch.cuda.get_device_name(0))
trainer.train()


def macro_f1(ds):
    out = trainer.predict(ds)
    preds = np.argmax(out.predictions, axis=1)
    return evaluate_task_a_macro_f1(to_words(out.label_ids), to_words(preds)), preds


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

idx = val.index[val["lang"] == "EN"].tolist()
en, _ = macro_f1(val_ds.select(idx))
idx = val.index[val["lang"] == "IT"].tolist()
it, _ = macro_f1(val_ds.select(idx))
idx = val.index[val["lang"] == "NL"].tolist()
nl, _ = macro_f1(val_ds.select(idx))
fa, _ = macro_f1(fa_ds)

#append all the run results to results file 
with open("results.txt", "a") as f:
    f.write(f"model={model_name}, lr={args.learning_rate}, epochs={args.num_train_epochs}, warmup={args.warmup_steps}, batch={args.per_device_train_batch_size}, max_length={max_length}, seed={SEED}, "
            f"EN={en:.4f}, IT={it:.4f}, NL={nl:.4f}, FA={fa:.4f}, overall={overall:.4f}\n")

#saving wrong predictions for error analysis
out = trainer.predict(val_ds)
preds = out.predictions.argmax(axis=1)

wrong = val.copy()
wrong["pred"] = preds
wrong = wrong[wrong["label"] != wrong["pred"]]
wrong[["lang", "yt_title", "yt_comment", "label", "pred"]].to_csv("errors.csv", index=False)
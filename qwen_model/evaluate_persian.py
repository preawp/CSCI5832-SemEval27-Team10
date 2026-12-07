import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, classification_report


data_fa = pd.read_csv("StereoQueerEval_FA_development.tsv", sep="\t")
print("Persian examples:", len(data_fa))


model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=2
)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)

#load best saved model
checkpoint = torch.load(
    "picked_best_multilingual_2layers_8epochs_head.pt",
    map_location=device
)

model.model.layers[-2:].load_state_dict(checkpoint["layers"])
model.score.load_state_dict(checkpoint["head"])

model.eval()

label_map = {0: "no", 1: "yes"}

true_labels = []
pred_labels = []


with torch.no_grad():
    for _, row in data_fa.iterrows():
        inputs = tokenizer(
            row["yt_comment"],
            return_tensors="pt",
            truncation=True,
            max_length=256
        ).to(device)

        outputs = model(**inputs)

        if not torch.isfinite(outputs.logits).all():
            raise ValueError("Non-finite logits")

        pred = torch.argmax(outputs.logits, dim=1).item()

        true_labels.append(row["stereotype"])
        pred_labels.append(label_map[pred])


print("\nPersian results:")
print("Macro F1:", f1_score(
    true_labels,
    pred_labels,
    labels=["no", "yes"],
    average="macro",
    zero_division=0
))

print(classification_report(
    true_labels,
    pred_labels,
    labels=["no", "yes"],
    zero_division=0
))
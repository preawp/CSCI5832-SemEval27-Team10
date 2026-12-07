
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, classification_report

from prepare_data import val_eng, val_it, val_nl
from prepare_data import test_eng, test_it, test_nl


#combine validation and test to to 80/20
shared_val_eng = pd.concat([val_eng, test_eng], ignore_index=True)
shared_val_it = pd.concat([val_it, test_it], ignore_index=True)
shared_val_nl = pd.concat([val_nl, test_nl], ignore_index=True)

shared_val = pd.concat([shared_val_eng,
    shared_val_it,
    shared_val_nl
], ignore_index=True)

print("EN validation:", len(shared_val_eng))
print("IT validation:", len(shared_val_it))
print("NL validation:", len(shared_val_nl))
print("Combined validation:", len(shared_val))


model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained( model_name,num_labels=2)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = model.to(device)

print("Device:", device)

#load picked model
checkpoint = torch.load(
    "picked_best_multilingual_2layers_8epochs_head.pt",
    map_location=device
)

model.model.layers[-2:].load_state_dict(checkpoint["layers"])
model.score.load_state_dict(checkpoint["head"])

model.eval()

reverse_label_map = {0: "no", 1: "yes"}


#evaluate on shared validation data, persian language is on sepparate file 
validation_sets = {
    "English": shared_val_eng,
    "Italian": shared_val_it,
    "Dutch": shared_val_nl,
    "Combined": shared_val
}

for language, data in validation_sets.items():

    predictions = []
    true_labels = []

    for _, row in data.iterrows():

        inputs = tokenizer(
            row["yt_comment"],
            return_tensors="pt",
            truncation=True,
            max_length=256
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        if not torch.isfinite(outputs.logits).all():
            raise RuntimeError("Invalid validation output")

        prediction = outputs.logits.argmax(dim=1).item()

        predictions.append(reverse_label_map[prediction])
        true_labels.append(row["stereotype"])

    score = f1_score(
        true_labels,
        predictions,
        labels=["yes", "no"],
        average="macro",
        zero_division=0
    )

    print("\nLanguage:", language)
    print("Shared validation Macro F1:", score)
    print(classification_report(
        true_labels,
        predictions,
        zero_division=0
    ))

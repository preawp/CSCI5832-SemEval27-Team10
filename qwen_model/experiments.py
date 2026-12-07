import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, classification_report

from prepare_data import train_eng, train_it, train_nl
from prepare_data import val_eng, val_it, val_nl
from prepare_data import test_eng, test_it, test_nl


train_df = pd.concat([train_eng, train_it, train_nl], ignore_index=True)
val_df = pd.concat([val_eng, val_it, val_nl], ignore_index=True)
test_df = pd.concat([test_eng, test_it, test_nl], ignore_index=True)


model_name = "Qwen/Qwen2.5-0.5B-Instruct"


#partial fine-tuning Qwen / our best-perfromed Qwen model

torch.manual_seed(42)

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = model.to(device)

print("Device:", device)

#freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False

#train last two transformer layers
for param in model.model.layers[-2:].parameters():
    param.requires_grad = True

#train classification layer
for param in model.score.parameters():
    param.requires_grad = True

label_map = {"no": 0, "yes": 1}
reverse_label_map = {0: "no", 1: "yes"}

#class weights for handle class imbalance
class_counts = train_df["stereotype"].value_counts()

class_weights = torch.tensor([
    len(train_df) / (2 * class_counts["no"]),
    len(train_df) / (2 * class_counts["yes"])
], dtype=torch.float32).to(device)

print("Class weights:", class_weights)

#parameters we wanna to train
trainable_params = [
    param for param in model.parameters()
    if param.requires_grad
]

optimizer = torch.optim.AdamW(
    trainable_params,
    lr=2e-5
)

epochs = 8

best_score = -1
patience = 3
no_improvement = 0
best_epoch = 0

for epoch in range(epochs):

    model.eval()
    model.model.layers[-2:].train()
    model.score.train()
    total_loss = 0

    shuffled_train = train_df.sample(
        frac=1,
        random_state=42 + epoch
    )

    for i, (_, row) in enumerate(shuffled_train.iterrows()):

        comment = row["yt_comment"]
        label = label_map[row["stereotype"]]

        inputs = tokenizer(
            comment,
            return_tensors="pt",
            truncation=True,
            max_length=256
        ).to(device)

        labels = torch.tensor([label]).to(device)

        optimizer.zero_grad()


        outputs = model(**inputs, labels=labels)
        loss = outputs.loss * class_weights[label]

        if not torch.isfinite(loss):
            raise RuntimeError(f"Invalid loss at sample {i + 1}")

        loss.backward()

        #normalize gradient
        torch.nn.utils.clip_grad_norm_(
            trainable_params,
            max_norm=1.0,
            error_if_nonfinite=True
        )

        optimizer.step()

        #check each 100 about the progress
        total_loss += loss.item()

        if (i + 1) % 100 == 0:
            print(
                "Epoch:", epoch + 1,
                "| Training:", i + 1, "/", len(train_df),
                "| Average loss:", round(total_loss / (i + 1), 4)
            )

    print("Epoch:", epoch + 1)
    print("Average loss:", total_loss / len(train_df))

    #validation
    model.eval()

    predictions = []
    true_labels = []

    for _, row in val_df.iterrows():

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

    #evaluation
    score = f1_score(
        true_labels,
        predictions,
        labels=["yes", "no"],
        average="macro",
        zero_division=0
    )

    print("\nEpoch:", epoch + 1)
    print("Validation Macro F1:", score)
    print(classification_report(true_labels, predictions, zero_division=0))

    #save the best transformer layers and classification layer
    if score > best_score:
        best_score = score
        best_epoch = epoch + 1
        no_improvement = 0

        torch.save(
            {
                "layers": model.model.layers[-2:].state_dict(),
                "head": model.score.state_dict()
            },
            "best_multilingual_2layers_8epochs_head.pt"
        )

        print("Best model saved")

    else:
        no_improvement += 1
        print("No improvement:", no_improvement)

    if no_improvement >= patience:
        print("Early stopping")
        break


checkpoint = torch.load(
    "best_multilingual_2layers_8epochs_head.pt",
    map_location=device
)

model.model.layers[-2:].load_state_dict(checkpoint["layers"])
model.score.load_state_dict(checkpoint["head"])

print("\nBest epoch:", best_epoch)
print("Best validation Macro F1:", best_score)


#test
model.eval()

test_sets = {
    "English": test_eng,
    "Italian": test_it,
    "Dutch": test_nl,
    "Combined": test_df
}

for language, data in test_sets.items():

    test_predictions = []
    test_labels = []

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
            raise RuntimeError("Invalid test output")

        prediction = outputs.logits.argmax(dim=1).item()

        test_predictions.append(reverse_label_map[prediction])
        test_labels.append(row["stereotype"])

    test_score = f1_score(
        test_labels,
        test_predictions,
        labels=["yes", "no"],
        average="macro",
        zero_division=0
    )

    print("\nLanguage:", language)
    print("Test Macro F1:", test_score)
    print(classification_report(
        test_labels,
        test_predictions,
        zero_division=0
    ))

del checkpoint
del optimizer
del trainable_params
del model

#4. partial fine-tuning
#class weights enabled
#learning rate = 2e-5, seed = 42

#last 2 layers + classification head (1 epoch)
#average loss: 2.0288
#val f1: 0.5825
#EN: 0.6649, IT: 0.5128, NL: 0.5746
#combined test f1: 0.6136
#accuracy: 0.72, recall for yes: 0.29

#recall for yes
#EN: 0.38, IT: 0.11, NL: 0.27

#did better than training only the head for 1 epoch
#combined f1 went from 0.5647 to 0.6136


#5. tried last 6 layers (1 epoch)
#average loss: 2.0509
#val f1: 0.3736
#EN test f1: 0.3732
#recall for yes: 0.00 on validation

#model predicted everything as no
#learning rate might be too high but not sure
#decided to go back to 2 layers and train longer


#6. last 2 layers (3 epochs)
#epoch 1: loss 2.0288, val f1 0.5825
#epoch 2: loss 1.3752, val f1 0.6521
#epoch 3: loss 0.8796, val f1 0.6488

#best epoch = 2
#EN: 0.7374, IT: 0.5786, NL: 0.6256
#combined test f1: 0.6890
#accuracy: 0.73
#precision for yes: 0.60
#recall for yes: 0.56
#f1 for yes: 0.58

#combined f1 went from 0.6297 to 0.6890
#recall for yes improved from 0.35 to 0.56
#Italian is still the hardest
#val f1 dropped a bit after epoch 2


#7. last 2 layers (8 epochs)
#epoch 1: loss 2.0288, val f1 0.5825
#epoch 2: loss 1.3752, val f1 0.6521
#epoch 3: loss 0.8796, val f1 0.6488
#epoch 4: loss 0.4589, val f1 0.6558
#epoch 5: loss 0.2536, val f1 0.6389
#epoch 6: loss 0.1779, val f1 0.6672
#epoch 7: loss 0.1836, val f1 0.6599
#epoch 8: loss 0.1471, val f1 0.6573

#best epoch = 6
#EN: 0.7122, IT: 0.6322, NL: 0.6137
#combined test f1: 0.6818
#accuracy: 0.73, recall for yes: 0.53

#highest val f1 so far
#Italian improved from 0.5786 to 0.6322
#combined test f1 dropped a bit from 0.6890

#training loss kept decreasing overall
#val f1 dropped after epoch 6
#might be overfitting in later epochs
#using epoch 6 bc it has the highest val f1

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, classification_report
from prepare_data import train_df, val_df

torch.manual_seed(42)

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

model.config.pad_token_id = tokenizer.pad_token_id

# Select device
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

model = model.to(device)

print("Device:", device)

# Freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False

# Train only the classification layer
for param in model.score.parameters():
    param.requires_grad = True

label_map = {"no": 0, "yes": 1}
reverse_label_map = {0: "no", 1: "yes"}

optimizer = torch.optim.AdamW(
    model.score.parameters(),
    lr=2e-5
)

# Train model
epochs = 1

for epoch in range(epochs):

    model.eval()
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
        loss = outputs.loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (i + 1) % 100 == 0:
            print(
                "Training:", i + 1, "/", len(train_df),
                "| Average loss:", round(total_loss / (i + 1), 4)
            )

    print(
        "Epoch:", epoch + 1,
        "| Average loss:", total_loss / len(train_df)
    )

# Evaluate model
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

    prediction = outputs.logits.argmax(dim=1).item()

    predictions.append(reverse_label_map[prediction])
    true_labels.append(row["stereotype"])

# Calculate Macro F1
score = f1_score(
    true_labels,
    predictions,
    labels=["yes", "no"],
    average="macro",
    zero_division=0
)

print("\nMacro F1:", score)

print("\nClassification report:")
print(classification_report(
    true_labels,
    predictions,
    zero_division=0
))

# Results after 1 epoch without extracted features
# Macro F1: 0.5501
# Accuracy: 0.57
# Better than zero-shot Qwen but slightly lower than logistic regression
# Only the classification layer was trained due to memory limitations
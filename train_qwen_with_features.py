import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, classification_report
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from prepare_data import train_df, val_df

torch.manual_seed(42)

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
analyzer = SentimentIntensityAnalyzer()

# Extract text and sentiment features
def extract_features(comment):
    sentiment = analyzer.polarity_scores(comment)

    features = (
        f"Character count: {len(comment)}\n"
        f"Word count: {len(comment.split())}\n"
        f"Uppercase count: {sum(c.isupper() for c in comment)}\n"
        f"Lowercase count: {sum(c.islower() for c in comment)}\n"
        f"Exclamation marks: {comment.count('!')}\n"
        f"Question marks: {comment.count('?')}\n"
        f"Positive sentiment: {sentiment['pos']}\n"
        f"Negative sentiment: {sentiment['neg']}\n"
        f"Neutral sentiment: {sentiment['neu']}\n"
        f"Compound sentiment: {sentiment['compound']}\n"
        f"Comment: {comment}"
    )

    return features

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False

device = torch.device("cpu")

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

        text = extract_features(row["yt_comment"])
        label = label_map[row["stereotype"]]

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256
        ).to(device)

        labels = torch.tensor([label]).to(device)

        optimizer.zero_grad()

        outputs = model(**inputs, labels=labels)
        loss = outputs.loss

        # Check for invalid loss
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Invalid loss at sample {i + 1}"
            )

        loss.backward()

        # Prevent large gradient updates
        torch.nn.utils.clip_grad_norm_(
            model.score.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True
        )

        optimizer.step()

        # Check model weights
        if not torch.isfinite(model.score.weight).all():
            raise RuntimeError(
                f"Invalid weights at sample {i + 1}"
            )

        total_loss += loss.item()

        if (i + 1) % 10 == 0:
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

    text = extract_features(row["yt_comment"])

    inputs = tokenizer(
        text,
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

# Results after 1 epoch with extracted features
# Macro F1: 0.5469
# Accuracy: 0.59
# Average training loss: 1.9994

# Features slightly improved accuracy but reduced Macro F1.
# The model was better at predicting no than yes.
# Training completed without NaN errors.
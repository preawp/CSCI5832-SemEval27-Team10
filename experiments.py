
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from prepare_data import train_df, val_df

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
analyzer = SentimentIntensityAnalyzer()


# text + sentiment features
def extract_features(comment):
    sentiment = analyzer.polarity_scores(comment)

    return {
        "Character count": len(comment),
        "Word count": len(comment.split()),
        "Uppercase count": sum(c.isupper() for c in comment),
        "Lowercase count": sum(c.islower() for c in comment),
        "Exclamation marks": comment.count("!"),
        "Question marks": comment.count("?"),
        "Positive sentiment": sentiment["pos"],
        "Negative sentiment": sentiment["neg"],
        "Neutral sentiment": sentiment["neu"],
        "Compound sentiment": sentiment["compound"]
    }


# 1. logistic regression model

X_train = pd.DataFrame(
    train_df["yt_comment"].apply(extract_features).tolist()
)

X_val = pd.DataFrame(
    val_df["yt_comment"].apply(extract_features).tolist()
)

# same features as previous experiment
X_train = X_train.drop(columns="Lowercase count")
X_val = X_val.drop(columns="Lowercase count")

X_train["Uppercase count"] = train_df["yt_comment"].str.count(r"[A-Z]").to_numpy()
X_val["Uppercase count"] = val_df["yt_comment"].str.count(r"[A-Z]").to_numpy()

y_train = train_df["stereotype"]
y_val = val_df["stereotype"]

# scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_val)

score = f1_score(
    y_val,
    predictions,
    labels=["yes", "no"],
    average="macro"
)

print("\nLogistic regression Macro F1:", score)
print(classification_report(y_val, predictions))

# previous results (EN)
# Macro F1: 0.5570
# Accuracy: 0.59
# recall for yes was still low (0.36)
# tried class_weight="balanced" too -> F1: 0.5352

del model


# 2. Qwen zero-shot w/o features

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

predictions = []
true_labels = []

for _, row in val_df.iterrows():

    messages = [
        {
            "role": "user",
            "content": (
                "Does the following comment contain a stereotype "
                "about LGBTQ+ people? Answer only yes or no.\n"
                f"Comment: {row['yt_comment']}"
            )
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            top_k=50
        )

    prediction = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip().lower().rstrip(".")

    predictions.append(prediction)
    true_labels.append(row["stereotype"])

    print("Actual:", row["stereotype"],
          "| Predicted:", prediction)

score = f1_score(
    true_labels,
    predictions,
    labels=["yes", "no"],
    average="macro",
    zero_division=0
)

print("\nZero-shot w/o features Macro F1:", score)

print("Invalid predictions:",
      sum(p not in ["yes", "no"] for p in predictions))

# previous results (EN)
# Macro F1: 0.3610
# official baseline: 0.4633 (different evaluation setup)
# tried lowercase comments too -> F1: 0.3552
# predicts mostly no

del model

#3. Qwen zero-shot w/ features 

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

predictions = []
true_labels = []

for _, row in val_df.iterrows():

    comment = row["yt_comment"]
    features = extract_features(comment)

    feature_text = ""

    for name, value in features.items():
        feature_text += f"{name}: {value}\n"

    # add features to prompt
    messages = [
        {
            "role": "user",
            "content": (
                "Does the following comment contain a stereotype "
                "about LGBTQ+ people? Answer only yes or no.\n"
                f"Comment: {comment}\n"
                f"{feature_text.rstrip()}"
            )
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            top_k=50
        )

    prediction = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip().lower().rstrip(".")

    predictions.append(prediction)
    true_labels.append(row["stereotype"])

    print("Actual:", row["stereotype"],
          "| Predicted:", prediction)

score = f1_score(
    true_labels,
    predictions,
    labels=["yes", "no"],
    average="macro",
    zero_division=0
)

print("\nZero-shot w/ features Macro F1:", score)

print(classification_report(
    true_labels,
    predictions,
    labels=["no", "yes"],
    zero_division=0
))

print("Invalid predictions:",
      sum(p not in ["yes", "no"] for p in predictions))

# previous results (EN)
# Macro F1: 0.4103
# better than zero-shot w/o features

del model


# # train Qwen w/o features

# torch.manual_seed(42)

# tokenizer = AutoTokenizer.from_pretrained(model_name)

# model = AutoModelForSequenceClassification.from_pretrained(
#     model_name,
#     num_labels=2
# )

# model.config.pad_token_id = tokenizer.pad_token_id
# model.config.use_cache = False

# # CPU for now, had memory + NaN issues with MPS
# device = torch.device("cpu")
# model = model.to(device)

# print("Device:", device)

# # freeze pretrained layers
# for param in model.parameters():
#     param.requires_grad = False

# # only train classification layer for now
# for param in model.score.parameters():
#     param.requires_grad = True

# label_map = {"no": 0, "yes": 1}
# reverse_label_map = {0: "no", 1: "yes"}

# optimizer = torch.optim.AdamW(
#     model.score.parameters(),
#     lr=2e-5
# )

# epochs = 1

# for epoch in range(epochs):

#     model.eval()
#     model.score.train()
#     total_loss = 0

#     shuffled_train = train_df.sample(
#         frac=1,
#         random_state=42 + epoch
#     )

#     for i, (_, row) in enumerate(shuffled_train.iterrows()):

#         comment = row["yt_comment"]
#         label = label_map[row["stereotype"]]

#         inputs = tokenizer(
#             comment,
#             return_tensors="pt",
#             truncation=True,
#             max_length=256
#         ).to(device)

#         labels = torch.tensor([label]).to(device)

#         optimizer.zero_grad()

#         outputs = model(**inputs, labels=labels)
#         loss = outputs.loss

#         # check for NaN
#         if not torch.isfinite(loss):
#             raise RuntimeError(f"Invalid loss at sample {i + 1}")

#         loss.backward()

#         # limit gradient size
#         torch.nn.utils.clip_grad_norm_(
#             model.score.parameters(),
#             max_norm=1.0,
#             error_if_nonfinite=True
#         )

#         optimizer.step()

#         if not torch.isfinite(model.score.weight).all():
#             raise RuntimeError(f"Invalid weights at sample {i + 1}")

#         total_loss += loss.item()

#         if (i + 1) % 100 == 0:
#             print(
#                 "Training:", i + 1, "/", len(train_df),
#                 "| Average loss:",
#                 round(total_loss / (i + 1), 4)
#             )

#     print(
#         "Epoch:", epoch + 1,
#         "| Average loss:", total_loss / len(train_df)
#     )

# # validation
# model.eval()

# predictions = []
# true_labels = []

# for _, row in val_df.iterrows():

#     inputs = tokenizer(
#         row["yt_comment"],
#         return_tensors="pt",
#         truncation=True,
#         max_length=256
#     ).to(device)

#     with torch.no_grad():
#         outputs = model(**inputs)

#     if not torch.isfinite(outputs.logits).all():
#         raise RuntimeError("Invalid validation output")

#     prediction = outputs.logits.argmax(dim=1).item()

#     predictions.append(reverse_label_map[prediction])
#     true_labels.append(row["stereotype"])

# score = f1_score(
#     true_labels,
#     predictions,
#     labels=["yes", "no"],
#     average="macro",
#     zero_division=0
# )

# print("\nTrained Qwen w/o features Macro F1:", score)

# print(classification_report(
#     true_labels,
#     predictions,
#     zero_division=0
# ))

# # previous results after 1 epoch (MPS)
# # Macro F1: 0.5501
# # Accuracy: 0.57
# # better than zero-shot but slightly lower than logistic
# # need to rerun on CPU with gradient clipping

# del optimizer
# del model


# # train Qwen w/ features 

# torch.manual_seed(42)

# tokenizer = AutoTokenizer.from_pretrained(model_name)

# model = AutoModelForSequenceClassification.from_pretrained(
#     model_name,
#     num_labels=2
# )

# model.config.pad_token_id = tokenizer.pad_token_id
# model.config.use_cache = False

# device = torch.device("cpu")
# model = model.to(device)

# print("Device:", device)

# # freeze pretrained layers
# for param in model.parameters():
#     param.requires_grad = False

# # train classification layer only
# for param in model.score.parameters():
#     param.requires_grad = True

# label_map = {"no": 0, "yes": 1}
# reverse_label_map = {0: "no", 1: "yes"}

# optimizer = torch.optim.AdamW(
#     model.score.parameters(),
#     lr=2e-5
# )

# epochs = 1

# for epoch in range(epochs):

#     model.eval()
#     model.score.train()
#     total_loss = 0

#     shuffled_train = train_df.sample(
#         frac=1,
#         random_state=42 + epoch
#     )

#     for i, (_, row) in enumerate(shuffled_train.iterrows()):

#         comment = row["yt_comment"]
#         features = extract_features(comment)

#         # add features before comment
#         text = ""

#         for name, value in features.items():
#             text += f"{name}: {value}\n"

#         text += f"Comment: {comment}"

#         label = label_map[row["stereotype"]]

#         inputs = tokenizer(
#             text,
#             return_tensors="pt",
#             truncation=True,
#             max_length=256
#         ).to(device)

#         labels = torch.tensor([label]).to(device)

#         optimizer.zero_grad()

#         outputs = model(**inputs, labels=labels)
#         loss = outputs.loss

#         # check for NaN
#         if not torch.isfinite(loss):
#             raise RuntimeError(f"Invalid loss at sample {i + 1}")

#         loss.backward()

#         torch.nn.utils.clip_grad_norm_(
#             model.score.parameters(),
#             max_norm=1.0,
#             error_if_nonfinite=True
#         )

#         optimizer.step()

#         if not torch.isfinite(model.score.weight).all():
#             raise RuntimeError(f"Invalid weights at sample {i + 1}")

#         total_loss += loss.item()

#         if (i + 1) % 100 == 0:
#             print(
#                 "Training:", i + 1, "/", len(train_df),
#                 "| Average loss:",
#                 round(total_loss / (i + 1), 4)
#             )

#     print(
#         "Epoch:", epoch + 1,
#         "| Average loss:", total_loss / len(train_df)
#     )

# # validation
# model.eval()

# predictions = []
# true_labels = []

# for _, row in val_df.iterrows():

#     comment = row["yt_comment"]
#     features = extract_features(comment)

#     text = ""

#     for name, value in features.items():
#         text += f"{name}: {value}\n"

#     text += f"Comment: {comment}"

#     inputs = tokenizer(
#         text,
#         return_tensors="pt",
#         truncation=True,
#         max_length=256
#     ).to(device)

#     with torch.no_grad():
#         outputs = model(**inputs)

#     if not torch.isfinite(outputs.logits).all():
#         raise RuntimeError("Invalid validation output")

#     prediction = outputs.logits.argmax(dim=1).item()

#     predictions.append(reverse_label_map[prediction])
#     true_labels.append(row["stereotype"])

# score = f1_score(
#     true_labels,
#     predictions,
#     labels=["yes", "no"],
#     average="macro",
#     zero_division=0
# )

# print("\nTrained Qwen w/ features Macro F1:", score)

# print(classification_report(
#     true_labels,
#     predictions,
#     zero_division=0
# ))

# # previous results after 1 epoch (CPU)
# # Macro F1: 0.5469
# # Accuracy: 0.59
# # Average training loss: 1.9994
# # Bit higher accuracy but lower F1 than w/o features
# # need same training settings before comparing


# # result in EN
# # Training samples: 2367
# # Validation samples: 622
# #
# # Logistic regression: 0.5570
# # Logistic regression balanced: 0.5352
# # Qwen zero-shot: 0.3610
# # Qwen zero-shot lowercase: 0.3552
# # Qwen zero-shot w/ features: 0.4103
# # Qwen trained w/o features: 0.5501
# # Qwen trained w/ features: 0.5469
# #
# # TODO:
# # rerun both training experiments on CPU
# # try more epochs + different learning rates
# # try with other languages!

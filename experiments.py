
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
#choose language for training and validation
from prepare_data import train_nl as train_df
from prepare_data import val_nl as val_df
from prepare_data import test_nl as test_df

#sota open source model in 4B league, recent model of qwen
#decision model -> as percent, sum as 1 , prev model is causal
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

# # text + sentiment features
# def extract_features(comment):
#     sentiment = analyzer.polarity_scores(comment)

#     return {
#         "Character count": len(comment),
#         "Word count": len(comment.split()),
#         "Uppercase count": sum(c.isupper() for c in comment),
#         "Lowercase count": sum(c.islower() for c in comment),
#         "Exclamation marks": comment.count("!"),
#         "Question marks": comment.count("?"),
#         "Positive sentiment": sentiment["pos"],
#         "Negative sentiment": sentiment["neg"],
#         "Neutral sentiment": sentiment["neu"],
#         "Compound sentiment": sentiment["compound"]
#     }



# # 2. Qwen zero-shot w/o features

# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForCausalLM.from_pretrained(model_name)
# model.eval()

# predictions = []
# true_labels = []

# for _, row in val_df.iterrows():

#     messages = [
#         {
#             "role": "user",
#             "content": (
#                 "Does the following comment contain a stereotype "
#                 "about LGBTQ+ people? Answer only yes or no.\n"
#                 f"Comment: {row['yt_comment']}"
#             )
#         }
#     ]

#     text = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True
#     )

#     inputs = tokenizer(text, return_tensors="pt")

#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=10,
#             do_sample=False,
#             temperature=1.0,
#             top_p=1.0,
#             top_k=50
#         )

#     prediction = tokenizer.decode(
#         outputs[0][inputs["input_ids"].shape[1]:],
#         skip_special_tokens=True
#     ).strip().lower().rstrip(".")

#     predictions.append(prediction)
#     true_labels.append(row["stereotype"])

#     print("Actual:", row["stereotype"],
#           "| Predicted:", prediction)

# score = f1_score(
#     true_labels,
#     predictions,
#     labels=["yes", "no"],
#     average="macro",
#     zero_division=0
# )

# print("\nZero-shot w/o features Macro F1:", score)

# print("Invalid predictions:",
#       sum(p not in ["yes", "no"] for p in predictions))

# # previous results (EN)
# # Macro F1: 0.3610
# # official baseline: 0.4633 (different evaluation setup)
# # tried lowercase comments too -> F1: 0.3552
# # predicts mostly no

# del model

# #3. Qwen zero-shot w/ features 

# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForCausalLM.from_pretrained(model_name)
# model.eval()

# predictions = []
# true_labels = []

# for _, row in val_df.iterrows():

#     comment = row["yt_comment"]
#     features = extract_features(comment)

#     feature_text = ""

#     for name, value in features.items():
#         feature_text += f"{name}: {value}\n"

#     # add features to prompt
#     messages = [
#         {
#             "role": "user",
#             "content": (
#                 "Does the following comment contain a stereotype "
#                 "about LGBTQ+ people? Answer only yes or no.\n"
#                 f"Comment: {comment}\n"
#                 f"{feature_text.rstrip()}"
#             )
#         }
#     ]

#     text = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True
#     )

#     inputs = tokenizer(text, return_tensors="pt")

#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=10,
#             do_sample=False,
#             temperature=1.0,
#             top_p=1.0,
#             top_k=50
#         )

#     prediction = tokenizer.decode(
#         outputs[0][inputs["input_ids"].shape[1]:],
#         skip_special_tokens=True
#     ).strip().lower().rstrip(".")

#     predictions.append(prediction)
#     true_labels.append(row["stereotype"])

#     print("Actual:", row["stereotype"],
#           "| Predicted:", prediction)

# score = f1_score(
#     true_labels,
#     predictions,
#     labels=["yes", "no"],
#     average="macro",
#     zero_division=0
# )

# print("\nZero-shot w/ features Macro F1:", score)

# print(classification_report(
#     true_labels,
#     predictions,
#     labels=["no", "yes"],
#     zero_division=0
# ))

# print("Invalid predictions:",
#       sum(p not in ["yes", "no"] for p in predictions))

# # previous results (EN)
# # Macro F1: 0.4103
# # better than zero-shot w/o features

# del model

def extract_features(comment):
    return {
        "Character count": len(comment),
        "Question marks": comment.count("?")
    }



#4. train Qwen w/o features

#4. train Qwen w/o features

torch.manual_seed(42)

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False

#use Mac GPU
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = model.to(device)

print("Device:", device)

#freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False

#only train classification layer
for param in model.score.parameters():
    param.requires_grad = True

label_map = {"no": 0, "yes": 1}
reverse_label_map = {0: "no", 1: "yes"}

optimizer = torch.optim.AdamW(
    model.score.parameters(),
    lr=2e-5
)

epochs = 1

#early stopping
best_score = -1
patience = 3
no_improvement = 0
best_epoch = 0

#training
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

        #tokenize token and stereotyoes load to tensor
        labels = torch.tensor([label]).to(device)

        #pretrain
        optimizer.zero_grad()

        #pass data
        outputs = model(**inputs, labels=labels)
        loss = outputs.loss

        #check for NaN
        if not torch.isfinite(loss):
            raise RuntimeError(f"Invalid loss at sample {i + 1}")

        #backpropogation
        loss.backward()

        #normalize gradient
        torch.nn.utils.clip_grad_norm_(
            model.score.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True
        )

        #update optimizer next epoch will be better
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

    #save the best classification layer
    if score > best_score:
        best_score = score
        best_epoch = epoch + 1
        no_improvement = 0

        torch.save(
            model.score.state_dict(),
            "best_dutch_head.pt"
        )

        print("Best model saved")

    else:
        no_improvement += 1
        print("No improvement:", no_improvement)

    #stop if validation score does not improve
    if no_improvement >= patience:
        print("Early stopping")
        break


#load the best classification layer
model.score.load_state_dict(
    torch.load("best_dutch_head.pt", map_location=device)
)

print("\nBest epoch:", best_epoch)
print("Best validation Macro F1:", best_score)


#test
model.eval()

#test each language separately
test_sets = {
    "Dutch": test_df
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

    #test evaluation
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

del optimizer
del model

#joint multilingual training w/o features
#EN + IT + NL combined
#training: 6126
#validation: 731
#test: 770
#maximum 8 epochs, early stopping patience = 3
#learning rate = 2e-5
#only trained classification layer

#English test Macro F1: 0.6524
#Italian test Macro F1: 0.4463
#Dutch test Macro F1: 0.5430
#Combined test Macro F1: 0.6133
#Combined accuracy: 0.71

#English and Italian improved compared to separate training
#model still struggles to predict yes, especially Italian

#results for trained Qwen w/o features
#1 epoch, learning rate = 2e-5
#only trained classification layer
#80/10/10 split by video groups

#English
#training: 2367
#validation: 281
#test: 341
#validation Macro F1: 0.5286
#test Macro F1: 0.5837
#test accuracy: 0.62
#test recall for yes: 0.41
#model still better at predicting no than yes

#Italian
#training: 1859
#validation: 246
#test: 295
#average training loss: 2.1555
#validation Macro F1: 0.4396
#test Macro F1: 0.4294
#test accuracy: 0.75
#recall for yes: 0.00
#model predicts almost everything as no
#class imbalance might be the problem

#Dutch
#TODO: add results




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

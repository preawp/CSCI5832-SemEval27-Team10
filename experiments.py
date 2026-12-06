
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
#choose language for training and validation
from prepare_data import train_eng, train_it, train_nl
from prepare_data import val_eng, val_it, val_nl
from prepare_data import test_eng, test_it, test_nl
train_df = pd.concat([train_eng, train_it, train_nl], ignore_index=True)
val_df = pd.concat([val_eng, val_it, val_nl], ignore_index=True)
test_df = pd.concat([test_eng, test_it, test_nl], ignore_index=True)


model_name = "Qwen/Qwen2.5-0.5B-Instruct"


#4. train Qwen w/o features

# torch.manual_seed(42)

# tokenizer = AutoTokenizer.from_pretrained(model_name)

# model = AutoModelForSequenceClassification.from_pretrained(
#     model_name,
#     num_labels=2
# )

# model.config.pad_token_id = tokenizer.pad_token_id
# model.config.use_cache = False

# #use Mac GPU
# device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
# model = model.to(device)

# print("Device:", device)

# #freeze pretrained layers
# for param in model.parameters():
#     param.requires_grad = False

# #only train classification layer
# for param in model.score.parameters():
#     param.requires_grad = True

# label_map = {"no": 0, "yes": 1}
# reverse_label_map = {0: "no", 1: "yes"}

# #class weights for handle class imbalance
# class_counts = train_df["stereotype"].value_counts()

# class_weights = torch.tensor([
#     len(train_df) / (2 * class_counts["no"]),
#     len(train_df) / (2 * class_counts["yes"])
# ], dtype=torch.float32).to(device)

# print("Class weights:", class_weights)

# optimizer = torch.optim.AdamW(
#     model.score.parameters(),
#     lr=2e-5
# )

# epochs = 8

# #early stopping
# best_score = -1
# patience = 3
# no_improvement = 0
# best_epoch = 0

# #training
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

#         #tokenize token and stereotyoes load to tensor
#         labels = torch.tensor([label]).to(device)

#         #pretrain
#         optimizer.zero_grad()

#         #pass data
#         outputs = model(**inputs, labels=labels)
#         loss = outputs.loss * class_weights[label]

#         #check for NaN
#         if not torch.isfinite(loss):
#             raise RuntimeError(f"Invalid loss at sample {i + 1}")

#         #backpropogation
#         loss.backward()

#         #normalize gradient
#         torch.nn.utils.clip_grad_norm_(
#             model.score.parameters(),
#             max_norm=1.0,
#             error_if_nonfinite=True
#         )

#         #update optimizer next epoch will be better
#         optimizer.step()

#         #check each 100 about the progress
#         total_loss += loss.item()

#         if (i + 1) % 100 == 0:
#             print(
#                 "Epoch:", epoch + 1,
#                 "| Training:", i + 1, "/", len(train_df),
#                 "| Average loss:", round(total_loss / (i + 1), 4)
#             )

#     print("Epoch:", epoch + 1)
#     print("Average loss:", total_loss / len(train_df))

#     #validation
#     model.eval()

#     predictions = []
#     true_labels = []

#     for _, row in val_df.iterrows():

#         inputs = tokenizer(
#             row["yt_comment"],
#             return_tensors="pt",
#             truncation=True,
#             max_length=256
#         ).to(device)

#         with torch.no_grad():
#             outputs = model(**inputs)

#         if not torch.isfinite(outputs.logits).all():
#             raise RuntimeError("Invalid validation output")

#         prediction = outputs.logits.argmax(dim=1).item()

#         predictions.append(reverse_label_map[prediction])
#         true_labels.append(row["stereotype"])

#     #evaluation
#     score = f1_score(
#         true_labels,
#         predictions,
#         labels=["yes", "no"],
#         average="macro",
#         zero_division=0
#     )

#     print("\nEpoch:", epoch + 1)
#     print("Validation Macro F1:", score)
#     print(classification_report(true_labels, predictions, zero_division=0))

#     #save the best classification layer
#     if score > best_score:
#         best_score = score
#         best_epoch = epoch + 1
#         no_improvement = 0

#         torch.save(
#     model.score.state_dict(),
#     "best_multilingual_weighted_head.pt"
# )

#         print("Best model saved")

#     else:
#         no_improvement += 1
#         print("No improvement:", no_improvement)

#     #stop if validation score does not improve
#     if no_improvement >= patience:
#         print("Early stopping")
#         break


# #load the best classification layer
# model.score.load_state_dict(
#     torch.load("best_multilingual_weighted_head.pt", map_location=device)
# )

# print("\nBest epoch:", best_epoch)
# print("Best validation Macro F1:", best_score)


# #test
# model.eval()
 
# test_sets = {
#     "English": test_eng,
#     "Italian": test_it,
#     "Dutch": test_nl,
#     "Combined": test_df
# }

# for language, data in test_sets.items():

#     test_predictions = []
#     test_labels = []

#     for _, row in data.iterrows():

#         inputs = tokenizer(
#             row["yt_comment"],
#             return_tensors="pt",
#             truncation=True,
#             max_length=256
#         ).to(device)

#         with torch.no_grad():
#             outputs = model(**inputs)

#         if not torch.isfinite(outputs.logits).all():
#             raise RuntimeError("Invalid test output")

#         prediction = outputs.logits.argmax(dim=1).item()

#         test_predictions.append(reverse_label_map[prediction])
#         test_labels.append(row["stereotype"])

#     #test evaluation
#     test_score = f1_score(
#         test_labels,
#         test_predictions,
#         labels=["yes", "no"],
#         average="macro",
#         zero_division=0
#     )

#     print("\nLanguage:", language)
#     print("Test Macro F1:", test_score)
#     print(classification_report(
#         test_labels,
#         test_predictions,
#         zero_division=0
#     ))

# del optimizer
# del model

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
#training: 1900
#validation: 204
#test: 134
#average training loss: 2.0101
#validation Macro F1: 0.3496
#test Macro F1: 0.4309
#test accuracy: 0.65
#recall for yes: 0.04
#model predicts mostly no
#combined training performs much better




#joint multilingual training w/ class weights
#EN + IT + NL combined
#training: 6126
#validation: 731
#test: 770
#only trained classification layer
#no additional features
#learning rate = 2e-5
#random seed = 42
#class weight for no: 0.7985
#class weight for yes: 1.3376

#1 epoch results
#average training loss: 2.4243
#validation Macro F1: 0.5120
#English test Macro F1: 0.6008
#Italian test Macro F1: 0.4283
#Dutch test Macro F1: 0.4473
#Combined test Macro F1: 0.5647
#Combined accuracy: 0.68
#Combined recall for yes: 0.25

#8 epochs results
#early stopping patience = 3
#best epoch: 6
#best validation Macro F1: 0.5976
#English test Macro F1: 0.6653
#Italian test Macro F1: 0.4607
#Dutch test Macro F1: 0.5721
#Combined test Macro F1: 0.6297
#Combined accuracy: 0.71
#Combined recall for yes: 0.35

#recall for yes by language
#English: 0.56
#Italian: 0.03
#Dutch: 0.25

#comparison with unweighted multilingual training
#English: 0.6524 -> 0.6653
#Italian: 0.4463 -> 0.4607
#Dutch: 0.5430 -> 0.5721
#Combined: 0.6133 -> 0.6297

#observations
#class weighting improved Macro F1 across all three languages
#more epochs improved weighted model performance
#model still struggles to predict yes, especially Italian
#only detected 2 out of 71 Italian stereotype comments
#training loss decreased but validation F1 dropped after epoch 6
#possible overfitting
#results based on one random seed

#5. partial fine-tuning Qwen w/o features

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

#parameters that we want to train
trainable_params = [
    param for param in model.parameters()
    if param.requires_grad
]

optimizer = torch.optim.AdamW(
    trainable_params,
    lr=2e-5
)

epochs = 8

#early stopping
best_score = -1
patience = 3
no_improvement = 0
best_epoch = 0

#training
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

        #tokenize token and stereotyoes load to tensor
        labels = torch.tensor([label]).to(device)

        #pretrain
        optimizer.zero_grad()

        #pass data
        outputs = model(**inputs, labels=labels)
        loss = outputs.loss * class_weights[label]

        #check for NaN
        if not torch.isfinite(loss):
            raise RuntimeError(f"Invalid loss at sample {i + 1}")

        #backpropogation
        loss.backward()

        #normalize gradient
        torch.nn.utils.clip_grad_norm_(
            trainable_params,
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

    #stop if validation score does not improve
    if no_improvement >= patience:
        print("Early stopping")
        break


#load the best transformer layers and classification layer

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

del checkpoint
del optimizer
del trainable_params
del model


#most recent 
#7. partial fine-tuning Qwen w/ linguistic features

#EN + IT + NL combined
#train last 2 transformer layers and classification layer
#remaining 22 transformer layers frozen
#class weights enabled
#learning rate = 2e-5
#random seed = 42
#1 epoch

#selected features
#character count
#question mark count

#reason for selecting these features
#stereotype comments tend to be longer across all 3 languages
#stereotype comments also contain more question marks on average
#word count might be redundant with character count
#VADER sentiment not used due to multilingual limitations

#reason for using only 2 layers
#training 2 layers improved performance compared to head-only training for 1 epoch
#training 6 layers resulted in predicting everything as no
#decided not to increase the number of trainable layers for now

#keep other training settings the same
#compare with previous 2-layer experiment without features
#check if adding linguistic features improves Macro F1
#check if features help detect more stereotype comments
#especially for Italian




######
#results for partial fine-tuning with 2 layers and 3 epochs
#multilingual training with class weights and no additional features
#train last two transformer layers and classification head

#epoch 1
#average loss: 2.028849609171853
#validation macro f1: 0.58252047226716

#epoch 2
#average loss: 1.3751511567752557
#validation macro f1: 0.6520690740303674

#epoch 3
#average loss: 0.8795818283703974
#validation macro f1: 0.6487556748517083

#best epoch: 2
#best validation macro f1: 0.6520690740303674

#test results
#english macro f1: 0.7373617140456519
#italian macro f1: 0.578579247138272
#dutch macro f1: 0.6256286086794561
#combined macro f1: 0.6890384615384615

#combined accuracy: 0.73
#combined yes precision: 0.60
#combined yes recall: 0.56
#combined yes f1: 0.58

#observations
#partial fine-tuning improved performance in all three languages
#compared to training only the classification head
#combined macro f1 improved from 0.6297 to 0.6890
#stereotype recall improved from 0.35 to 0.56
#italian is still the most difficult language
#validation f1 slightly decreased after epoch 2
#possible beginning of overfitting
#best performing Qwen experiment so far
################



#partial fine-tuning w/o features
#EN + IT + NL combined
#training: 6126
#validation: 731
#test: 770
#trained last 2 transformer layers and classification layer
#remaining 22 transformer layers frozen
#class weights enabled
#class weight for no: 0.7985
#class weight for yes: 1.3376
#learning rate = 2e-5
#random seed = 42
#1 epoch
#device: MPS

#results
#average training loss: 2.0288
#validation Macro F1: 0.5825
#validation accuracy: 0.66
#English test Macro F1: 0.6649
#Italian test Macro F1: 0.5128
#Dutch test Macro F1: 0.5746
#Combined test Macro F1: 0.6136
#Combined accuracy: 0.72

#recall for yes by language
#English: 0.38
#Italian: 0.11
#Dutch: 0.27
#Combined: 0.29

#comparison with weighted head-only training (1 epoch)
#average training loss: 2.4243 -> 2.0288
#validation Macro F1: 0.5120 -> 0.5825
#English: 0.6008 -> 0.6649
#Italian: 0.4283 -> 0.5128
#Dutch: 0.4473 -> 0.5746
#Combined: 0.5647 -> 0.6136

#observations
#partial fine-tuning improved F1 across all languages
#Dutch had the largest improvement
#Italian and Dutch achieved their highest F1 so far
#Italian recall for yes improved from 0.00 to 0.11
#combined accuracy improved from 0.68 to 0.72
#training completed without memory or NaN errors
#model still struggles to predict yes
#previous weighted head-only model at epoch 6
#still has the highest combined test F1 of 0.6297
#results based on one random seed

#next experiment
#try training last 6 transformer layers for 1 epoch
#keep other settings the same for comparison

#6. partial fine-tuning Qwen w/o features (6 layers), deleted becauase it does worse 

#trained last 6 transformer layers and classification layer
#remaining 18 transformer layers frozen
#class weights enabled
#learning rate = 2e-5
#random seed = 42
#1 epoch

#results
#average training loss: 2.0509
#validation Macro F1: 0.3736
#English test Macro F1: 0.3732
#validation recall for yes: 0.00

#observations
#validation F1 decreased from 0.5825 to 0.3736
#model predicted everything as no on validation and English test
#training loss decreased but classification performance got worse
#learning rate might be too high for training more layers
#updating more layers might disrupt pretrained representations
#exact reason is not confirmed

#removed from active code due to poor performance
#decided to continue with last 2 layers instead
#next experiment: train last 2 layers for 3 epochs


#ignore below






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
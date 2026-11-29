import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report
from prepare_data import train_df, val_df

analyzer = SentimentIntensityAnalyzer()


# Extract text and sentiment features
def extract_features(df):
    features = pd.DataFrame(index=df.index)

    features["char_count"] = df["yt_comment"].str.len()
    features["word_count"] = df["yt_comment"].str.split().str.len()
    features["exclamation_count"] = df["yt_comment"].str.count("!")
    features["question_count"] = df["yt_comment"].str.count(r"\?")
    features["uppercase_count"] = df["yt_comment"].str.count(r"[A-Z]")

    sentiment = df["yt_comment"].apply(analyzer.polarity_scores)

    features["positive"] = sentiment.apply(lambda x: x["pos"])
    features["negative"] = sentiment.apply(lambda x: x["neg"])
    features["neutral"] = sentiment.apply(lambda x: x["neu"])
    features["compound"] = sentiment.apply(lambda x: x["compound"])

    return features


# Prepare features and labels
X_train = extract_features(train_df)
X_val = extract_features(val_df)

y_train = train_df["stereotype"]
y_val = val_df["stereotype"]

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# Train logistic regression
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# Predict validation labels
predictions = model.predict(X_val)

# Evaluate model
score = f1_score(
    y_val, predictions,
    labels=["yes", "no"],
    average="macro"
)

print("\nMacro F1:", score)
print("\nClassification report:")
print(classification_report(y_val, predictions))

# Results (EN):
# Training samples: 2367
# Validation samples: 622
# Macro F1: 0.5570
# Accuracy: 0.59
#
# Logistic regression better than Qwen.
# Model performs better on no than yes labels.
# Recall for yes is still low (0.36).

# Balanced model results:
# Macro F1: 0.5352
# Accuracy: 0.54
# Recall for yes increased from 0.36 to 0.64.
# However, overall Macro F1 decreased.
# Original logistic regression performed better in Macro F1.
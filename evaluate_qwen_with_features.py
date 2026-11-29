
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import f1_score, classification_report
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from prepare_data import val_df

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

analyzer = SentimentIntensityAnalyzer()

predictions = []
true_labels = []

for _, row in val_df.iterrows():

    comment = row["yt_comment"]

    # Extract text features
    char_count = len(comment)
    word_count = len(comment.split())
    uppercase_count = sum(c.isupper() for c in comment)
    lowercase_count = sum(c.islower() for c in comment)
    exclamation_count = comment.count("!")
    question_count = comment.count("?")

    # Extract sentiment features
    sentiment = analyzer.polarity_scores(comment)

    # Include text features in the prompt
    messages = [
        {
            "role": "user",
            "content": (
                "Does the following comment contain a stereotype "
                "about LGBTQ+ people? Answer only yes or no.\n"
                f"Comment: {comment}\n"
                f"Character count: {char_count}\n"
                f"Word count: {word_count}\n"
                f"Uppercase count: {uppercase_count}\n"
                f"Lowercase count: {lowercase_count}\n"
                f"Exclamation marks: {exclamation_count}\n"
                f"Question marks: {question_count}\n"
                f"Positive sentiment: {sentiment['pos']}\n"
                f"Negative sentiment: {sentiment['neg']}\n"
                f"Neutral sentiment: {sentiment['neu']}\n"
                f"Compound sentiment: {sentiment['compound']}"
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

    print("Actual:", row["stereotype"], "| Predicted:", prediction)

# Evaluate model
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
    labels=["no", "yes"],
    zero_division=0
))

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import f1_score
from prepare_data import val_df

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

predictions = []
true_labels = []

# 20 validation samples/done
# Evaluate the full validation set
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

# Calculate Macro F1
score = f1_score(
    true_labels,
    predictions,
    labels=["yes", "no"],
    average="macro",
    zero_division=0
)

print("\nMacro F1:", score)

# Zero-shot results (EN):
# Model: Qwen2.5-0.5B-Instruct
# Validation samples: 622
# Macro F1: 0.3610
# Official baseline: 0.4633
# Model predicts mostly no and struggles with yes 

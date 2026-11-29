from transformers import AutoTokenizer, AutoModelForCausalLM

# Load pretrained Qwen model
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

print("loaded successfully")

# Test the model with a sample comment
messages = [
    {
        "role": "user",
        "content": (
            "Does the following comment contain a stereotype "
            "about LGBTQ+ people? Answer only yes or no.\n"
            "Comment: Everyone deserves equal rights."
        )
    }
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(text, return_tensors="pt")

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
)

print("Prediction:", prediction)
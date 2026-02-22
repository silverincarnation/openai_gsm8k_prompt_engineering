import pandas as pd
from dotenv import load_dotenv
import os
from openai import OpenAI
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
test_df = pd.read_csv("df_sample_250.csv")
splits = {'train': 'main/train-00000-of-00001.parquet', 'test': 'main/test-00000-of-00001.parquet'}
df = pd.read_parquet("hf://datasets/openai/gsm8k/" + splits["train"])
sample_250 = df.sample(n=250, random_state=1)
train_df = df.drop(sample_250.index).sample(n=100, random_state=1)
train_df['correct_answer'] = train_df['answer'].str.extract(r'####\s*([0-9]+)')
client = OpenAI(api_key=api_key)

fixed_prefix = """You are a professional mathematician."""
fixed_suffix = """
Return ONLY the final numeric answer.
Do NOT include any words, explanation, units, or symbols.
Do NOT repeat the question.
Output format: just a number.

Question:
"""

initial_instruction = "Solve the following math problem carefully. Do the reasoning internally."


def evaluate(instruction, data):
    preds = []

    for _, row in data.iterrows():
        prompt = f"{fixed_prefix}{instruction}\n{fixed_suffix}{row['question']}"
        response = client.responses.create(
            model="gpt-4o-mini",
            temperature=0,
            input=prompt
        )
        preds.append(response.output_text.strip())

    preds = pd.to_numeric(preds, errors="coerce")
    answers = pd.to_numeric(data["correct_answer"], errors="coerce")

    return (preds == answers).mean()


def propose_new(history, n=3):
    top = sorted(history, key=lambda x: x["acc"], reverse=True)[:3]
    history_text = "\n".join([f'"{h["inst"]}" - {h["acc"]:.2%}' for h in top])

    prompt = f"""
We are optimizing instructions for math problem solving.

Current best instructions:
{history_text}

Propose {n} new instruction variants that may improve accuracy.
One per line.
"""

    response = client.responses.create(
        model="gpt-4o-mini",
        temperature=0.8,
        input=prompt
    )

    return [
        line.strip().strip('"')
        for line in response.output_text.split("\n")
        if line.strip()
    ][:n]

history = []
print("Evaluating initial instruction")
acc = evaluate(initial_instruction, train_df)
history.append({"inst": initial_instruction, "acc": acc})
print(f"Initial train accuracy: {acc}")

for i in range(5):
    print()
    print(f"Iteration {i+1}")
    candidates = propose_new(history)

    for inst in candidates:
        acc = evaluate(inst, train_df)
        history.append({"inst": inst, "acc": acc})
        print(f"Train accuracy:{acc}")

best = max(history, key=lambda x: x["acc"])
test_acc = evaluate(best["inst"], test_df)

print()
print("Best instruction:")
print(best["inst"])
print(f"Train Accuracy: {best['acc']}")
print(f"Test accuracy: {test_acc}")

with open("best_prompt.txt", "w") as f:
    f.write(fixed_prefix + best["inst"] + fixed_suffix)
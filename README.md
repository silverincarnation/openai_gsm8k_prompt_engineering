[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/coAVFujI)
# LLM prompt engineering

---

## Introduction

This project investigates the impact of prompt engineering techniques on large language model performance. We evaluate **GPT-4o-mini** on the [GSM8K Dataset](https://huggingface.co/datasets/openai/gsm8k), a benchmark of grade school math word problems designed to test multi-step mathematical reasoning.

We implement an automated scoring framework to measure model accuracy under different prompting strategies, including:

- A baseline prompt (no prompt engineering)
- An improved prompt
- A manual prompt engineering technique (few-shot)
- An automated prompt optimization method (OPRO)

The first three prompts are implemented in `EDA.ipynb`, while the automated prompt (OPRO) is implemented in `OPRO.py`.
## Evaluation Strategy

---

Since GSM8K consists of grade school math problems with numerical answers, the evaluation process is relatively straightforward. We extract the correct answer directly from the dataset and require the LLM to return only the final numeric answer. By comparing the model’s prediction with the ground-truth answer, we compute the overall accuracy of the LLM.

To reduce computational cost, we set `random_state=1` in pandas and randomly sampled 250 questions as our evaluation set. For the OPRO method, after removing these 250 evaluation questions, we again set `random_state=1` and sampled an additional 100 questions to serve as the training set for prompt optimization.

---

## baseline prompt

prompt:
```
Answer the following question.

Question:
{question} # a single question from the dataset

Return the final answer as a number.
```
percentage of correct answer: 0.004

---

## improved prompt

prompt:
```
You are a professional mathematician.

Solve the following math problem carefully. Do the reasoning internally.

Return ONLY the final numeric answer.
Do NOT include any words, explanation, units, or symbols.
Do NOT repeat the question.
Output format: just a number.

Question:
{question}
```
percentage of correct answer: 0.304

---

## Few shot prompt

prompt:
```
You are a professional mathematician.

Solve the following math problem carefully. Do the reasoning internally.

Return ONLY the final numeric answer.
Do NOT include any words, explanation, units, or symbols.
Do NOT repeat the question.
Output format: just a number.

Example1:
Question:
There are 4 cats for every 2 dogs. If there are 20 cats, how many animals are there in total?
Reasoning:
The ratio of cats to dogs is 4:2.
That simplifies to 2:1.
If there are 20 cats, then the scale factor is 20/2 = 10.
So dogs = 1 * 10 = 10.
Total animals = 20 + 10 = 30.
Return:
30

Example2:
Question:
Sarah spends 30 minutes cleaning her room and half as long organizing her desk. Then she walks 2 miles at a speed of 4 miles per hour. How much time does she spend in total?
Reasoning:
Sarah cleans her room for 30 minutes.
She organizes her desk for half as long, so 30/2 = 15 minutes.
Time spent indoors = 30 + 15 = 45 minutes.
She walks 2 miles at 4 miles per hour.
Time = distance/speed = 2/4 = 0.5 hours.
0.5 hours = 30 minutes.
Total time = 45 + 30 = 75 minutes.
Return:
75

Now it's your turn.
Question:
{question}
```
percentage of correct answer: 0.304

---

## OPRO prompt

prompt:
```
You are a professional mathematician.

Systematically tackle the math problem by breaking it into manageable sections and double-checking your calculations at each stage.

Return ONLY the final numeric answer.
Do NOT include any words, explanation, units, or symbols.
Do NOT repeat the question.
Output format: just a number.

Question:
{question}
```
percentage of correct answer: 0.308

---

## Results and Observations

The baseline prompt achieves the lowest accuracy, likely because the model does not reliably follow the instruction “Return the final answer as a number.” In contrast, the improved prompt and the few-shot prompt obtain the same accuracy (0.304). This suggests that the improved prompt is already sufficient to enforce the desired output format, while few-shot examples do not provide an additional benefit.

For OPRO, I therefore chose to optimize only the most critical instruction sentence: **“Solve the following math problem carefully. Do the reasoning internally.”** Starting from this seed instruction, I ran 5 OPRO iterations using an additional 100-question training set. In each iteration, another GPT-4o-mini instance generated three candidate sub-prompts. I evaluated these candidates on the training set and retained the top-performing three (based on cumulative accuracy) to form the prompt pool for the next iteration. This process was repeated for 5 rounds.

The final OPRO-generated prompt improved training accuracy from 0.38 to over 0.41. When evaluated on the held-out test set (the original 250 questions), the accuracy reached 0.308. Overall, these results indicate that OPRO provides a measurable, though modest, improvement.

Notably, when generating new prompt candidates, I set `temperature=0.7` (instead of `temperature=0` used elsewhere) to encourage more diverse prompt variations and improve exploration during optimization.

---

## Environment Setup

The `requirements.txt` file lists all required Python packages needed to run the project.
The `.env` must contain an `OPENAI_API_KEY` variable for the LLM to function properly.


## Author

This project was designed by:

**Kaixuan Chen**  
M.S. in Machine Learning & Data Science  
Northwestern University

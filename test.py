from transformers import pipeline

generator = pipeline("text-generation", model="./fine-tuned", tokenizer="./fine-tuned")

print(generator("Question: What is AI?\nAnswer:", max_new_tokens=50))
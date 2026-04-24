from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

model_name = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# ✅ Fix padding
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

lora_config = LoraConfig(
    r=4,
    lora_alpha=8,
    target_modules=["c_attn"],
    lora_dropout=0.1,
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

data = [{"text": "Explain AI"}, {"text": "What is ML"}]

# ✅ FIX HERE
def tokenize(example):
    tokens = tokenizer(example["text"], truncation=True, padding="max_length")
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

from datasets import Dataset

dataset = Dataset.from_list(data)
dataset = dataset.map(tokenize)
dataset = dataset.remove_columns(["text"])
dataset.set_format(type="torch")

print(dataset[0])

training_args = TrainingArguments(
    output_dir="./output",
    per_device_train_batch_size=1,
    num_train_epochs=10
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

trainer.train()
model.save_pretrained("./fine-tuned")
tokenizer.save_pretrained("./fine-tuned")
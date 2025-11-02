#7 Experiment

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
import torch

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Apply LoRA configuration
config = LoraConfig(r=8, lora_alpha=32, target_modules=["c_attn"], lora_dropout=0.1)
model = get_peft_model(model, config)

# Simple training example
inputs = tokenizer("AI is transforming the world", return_tensors="pt")
labels = inputs.input_ids
outputs = model(**inputs, labels=labels)
loss = outputs.loss
loss.backward()

# Generate text
prompt = tokenizer("Once upon a time", return_tensors="pt")
output = model.generate(**prompt, max_length=40)
print(tokenizer.decode(output[0], skip_special_tokens=True))

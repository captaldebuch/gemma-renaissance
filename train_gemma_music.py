import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset

# 1. Configuration
MODEL_ID = "unsloth/gemma-4-E2B-it"
DATA_PATH = "processed_data/corpus.jsonl"
OUTPUT_DIR = "./gemma-music-lora"
MAX_LENGTH = 1024

def load_and_prepare_data(path):
    with open(path, 'r') as f:
        lines = f.readlines()
    
    data = [json.loads(line) for line in lines]
    
    formatted_data = []
    for entry in data:
        # Create a "Triple-Link" string
        metadata_str = f"Metadata: {json.dumps(entry['metadata'])}"
        midi_str = f"MIDI Logic: {json.dumps(entry['midi_logic'])}"
        not_str = f"Notation: {entry['notation']}"
        
        full_text = f"{metadata_str}\n{midi_str}\n{not_str}"
        formatted_data.append({"text": full_text})
    
    return Dataset.from_list(formatted_data)

def train():
    # Set MPS high watermark
    os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading dataset...")
    dataset = load_and_prepare_data(DATA_PATH)
    
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=MAX_LENGTH, padding="max_length")

    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

    print(f"Loading model {MODEL_ID} on CPU first...")
    # Load on CPU first as per strategy.txt
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="cpu" 
    )

    # 3. LoRA Configuration
    print("Configuring LoRA...")
    
    # Programmatically define target modules for the language model layers
    # Based on the model structure, there are 35 layers (0-34)
    target_modules = []
    for i in range(35):
        target_modules.extend([
            f"model.language_model.layers.{i}.self_attn.q_proj",
            f"model.language_model.layers.{i}.self_attn.v_proj",
            f"model.language_model.layers.{i}.self_attn.k_proj",
            f"model.language_model.layers.{i}.self_attn.o_proj",
            f"model.language_model.layers.{i}.mlp.gate_proj",
            f"model.language_model.layers.{i}.mlp.up_proj",
            f"model.language_model.layers.{i}.mlp.down_proj",
        ])

    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    
    # Move to MPS
    print("Moving model to MPS...")
    model.to("mps")
    
    model.gradient_checkpointing_enable()

    # 4. Training Arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        warmup_steps=50,
        max_steps=500, # Adjust as needed
        learning_rate=2e-4,
        fp16=False, # MPS doesn't support fp16 training in the same way as CUDA
        bf16=False, # Use float32 or float16 mixed precision if available, but MPS is picky
        logging_steps=10,
        save_strategy="steps",
        save_steps=100,
        optim="adamw_torch",
        report_to="none"
    )

    # 5. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    print("Starting training...")
    trainer.train()

    print("Saving adapter...")
    model.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))

if __name__ == "__main__":
    train()

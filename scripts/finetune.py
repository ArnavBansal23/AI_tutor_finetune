#!/usr/bin/env python3
"""
QLoRA Fine-tuning script for Qwen2.5-3B-Instruct using SFTTrainer.
Compatible with trl 1.6.0
"""
import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT       = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR   = os.path.join(ROOT, "04_dataset")
TRAIN_FILE = os.path.join(DATA_DIR, "train.jsonl")
VAL_FILE   = os.path.join(DATA_DIR, "val.jsonl")
OUTPUT_DIR = os.path.join(ROOT, "05_model", "qwen-tutor-adapters")

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
HF_TOKEN = os.environ.get("HF_TOKEN", None)

def main():
    print(f"Loading datasets from {DATA_DIR}...")
    dataset = load_dataset(
        "json",
        data_files={"train": TRAIN_FILE, "test": VAL_FILE}
    )

    # 1. Quantization config (NF4 QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    print(f"Loading base model: {MODEL_ID} in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        token=HF_TOKEN,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    # 2. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        token=HF_TOKEN,
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 3. Format dataset using chat template
    def format_example(example):
        return {
            "text": tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
        }

    dataset = dataset.map(format_example)
    print(f"Train: {len(dataset['train'])} | Val: {len(dataset['test'])}")

    # 4. LoRA config
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    # 5. Training config (SFTConfig replaces TrainingArguments in trl 1.6.0)
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        num_train_epochs=3,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        optim="paged_adamw_32bit",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        max_grad_norm=0.3,
        report_to="none",
        dataset_text_field="text",
        max_seq_length=2048,
    )

    # 6. Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        peft_config=peft_config,
        args=training_args,
        tokenizer=tokenizer,
    )

    print("Starting QLoRA fine-tuning...")
    trainer.train()

    print(f"\nSaving LoRA adapter to {OUTPUT_DIR}...")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done.")

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Baseline & Post-Training Evaluation Script.
Run before fine-tuning to get baseline, then after with ADAPTER_PATH set to compare.

Usage:
    # Baseline (before fine-tuning)
    HF_TOKEN=your_token python scripts/evaluate.py

    # After fine-tuning (set ADAPTER_PATH below)
    HF_TOKEN=your_token python scripts/evaluate.py
"""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ROOT          = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
HF_TOKEN      = os.environ.get("HF_TOKEN", None)

# Set to adapter path AFTER training to compare. Leave None for baseline.
# Example: ADAPTER_PATH = "../05_model/qwen-tutor-adapters"
ADAPTER_PATH = os.path.join(ROOT, "05_model", "qwen-tutor-adapters", "checkpoint-102")

SYSTEM_PROMPT = (
    "You are a friendly, knowledgeable tutor for students learning about "
    "AI, machine learning, generative AI, and AI agents. Explain concepts "
    "clearly and accurately, in a warm and encouraging tone, with simple "
    "examples where they help."
)

TEST_QUESTIONS = [
    "What is the difference between supervised and unsupervised learning?",
    "Can you walk me through how the attention mechanism works in a Transformer?",
    "What is the ReAct framework and how does it help AI agents?",
    "Why do large language models sometimes hallucinate facts?",
]

def main():
    # Determine output file based on whether adapter is provided
    if ADAPTER_PATH and os.path.exists(ADAPTER_PATH):
        output_file = os.path.join(ROOT, "05_model", "evaluation_finetuned.md")
    else:
        output_file = os.path.join(ROOT, "05_model", "evaluation_base.md")

    print(f"Loading base model: {BASE_MODEL_ID} in 4-bit NF4...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        token=HF_TOKEN,
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        token=HF_TOKEN,
        trust_remote_code=True,
    )

    # Load LoRA adapter if provided
    if ADAPTER_PATH and os.path.exists(ADAPTER_PATH):
        print(f"Injecting LoRA adapters from {ADAPTER_PATH}...")
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    else:
        print("No adapter path provided. Running BASELINE evaluation.")

    model.eval()

    os.makedirs(os.path.join(ROOT, "05_model"), exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"# Model Evaluation\n")
        f.write(f"**Base Model:** `{BASE_MODEL_ID}`\n")
        f.write(f"**Adapter:** `{ADAPTER_PATH}`\n\n")
        f.write("---\n\n")

        for i, question in enumerate(TEST_QUESTIONS, 1):
            print(f"Generating response {i}/{len(TEST_QUESTIONS)}: {question[:60]}...")

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": question},
            ]

            text_input = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = tokenizer(text_input, return_tensors="pt").to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=400,
                    temperature=0.1,
                    top_p=0.9,
                    do_sample=True,
                    repetition_penalty=1.05,
                    pad_token_id=tokenizer.eos_token_id,
                )

            # Isolate only the newly generated tokens
            input_length = inputs.input_ids.shape[1]
            generated_tokens = outputs[0][input_length:]
            response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

            f.write(f"### Q{i}: {question}\n\n")
            f.write(f"**Response:**\n{response}\n\n")
            f.write(f"**Word Count:** {len(response.split())} words\n\n")
            f.write("---\n\n")

            print(f"  → {len(response.split())} words")

    print(f"\nEvaluation complete. Results saved to {output_file}")

if __name__ == "__main__":
    main()
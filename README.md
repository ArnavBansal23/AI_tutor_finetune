# ML/AI Tutor — Fine-Tuned LLM Pipeline

An end-to-end pipeline for curating a domain-specific dataset and fine-tuning a small LLM to act as a warm, pedagogical AI tutor for Machine Learning, Deep Learning, and Generative AI / Agentic Systems.

## Overview

This project builds a small instruction-tuned language model (`Qwen2.5-3B-Instruct`) specialized as an AI tutor, using a synthetic Q&A dataset generated from curated web sources and Wikipedia, distilled through a larger teacher LLM (`Gemma 4 26B`).

```
Web sources + Wikipedia
        ↓
   Clean & chunk text
        ↓
Generate Q&A pairs (teacher LLM: Gemma 4 26B)
        ↓
   Filter, dedup, format (ChatML)
        ↓
QLoRA fine-tune (Qwen2.5-3B-Instruct)
        ↓
   Evaluate + interactive chat UI
```

## Pipeline

| Stage | Script | Description |
|---|---|---|
| 1. Source collection | `fetch_sources.py` | Downloads curated web sources from a manifest CSV |
| 1b. Wikipedia scraping | `fetch_wiki.py` | Scrapes Wikipedia pages from focused ML/AI/DL categories (no recursive subcategory crawl, to avoid topic drift) |
| 2. Text cleaning | `clean_text.py` | Extracts clean text from HTML/PDF/text sources using `trafilatura` and `PyMuPDF` |
| 3. Chunking | `chunk_text.py` | Splits cleaned text into ~500-word semantic chunks |
| 4. Q&A generation | `generate_pairs.py` | Uses a teacher LLM (Gemma 4 27B via vLLM) to generate structured, multi-sentence Q&A pairs per chunk |
| 5. Dataset assembly | `build_dataset.py` | Filters short/duplicate/leaky pairs, formats to ChatML, splits into train/val |
| 6. Fine-tuning | `finetune.py` | QLoRA fine-tuning via HuggingFace TRL `SFTTrainer` |
| 7. Evaluation | `evaluate.py` | Compares base vs. fine-tuned model responses on held-out questions |
| 8. Interactive testing | `chat.py` | Gradio chat UI for live testing of the fine-tuned tutor |

## Key Design Decisions

- **Teacher-distilled Q&A generation**: Raw text was converted into instruction-tuning pairs using a larger LLM (Gemma 4 27B) rather than training directly on raw text, teaching the model tutor *behavior* rather than just next-token prediction.
- **Answer depth enforcement**: A strict system prompt + 60-word minimum filter ensures every training answer is structured (direct answer → mechanism → example → practical tip), solving an early issue where generated answers were too short and clinical.
- **Bad-chunk filtering**: Quiz pages, conclusion sections, and other low-signal source pages are filtered out before generation to avoid wasting teacher-LLM calls on noise.
- **QLoRA**: 4-bit NF4 quantization + LoRA adapters (rank 16) allow fine-tuning a 3B model on a single GPU with minimal VRAM footprint.

## Dataset

- ~2,300 source chunks (485 from curated web sources across `machine-learning`, `generative-ai`, and `agentic-systems`; ~1,840 from focused Wikipedia categories)
- ~900 final Q&A pairs after generation, filtering, and deduplication
- Format: ChatML (`system` / `user` / `assistant` roles)

## Tech Stack

- **Training**: HuggingFace `transformers`, `trl`, `peft`, `bitsandbytes`
- **Serving (teacher LLM)**: `vLLM`
- **Data collection**: `wikipedia-api`, `trafilatura`, `PyMuPDF`, `BeautifulSoup`
- **Evaluation/Demo**: `Gradio`

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# 1. Collect sources
python scripts/fetch_sources.py
python scripts/fetch_wiki.py

# 2. Process into chunks
python scripts/clean_text.py
python scripts/chunk_text.py

# 3. Generate Q&A pairs (requires a running teacher LLM endpoint)
GEN_MODEL=gemma-4-26b GEN_BASE_URL=http://localhost:8088/v1 \
PAIRS_PER_CHUNK=3 CHUNKS_PER_PILLAR=80 \
python scripts/generate_pairs.py

# 4. Build final train/val dataset
python scripts/build_dataset.py

# 5. Fine-tune
HF_TOKEN=your_token python scripts/finetune.py

# 6. Evaluate
HF_TOKEN=your_token python scripts/evaluate.py

# 7. Chat with the fine-tuned model
HF_TOKEN=your_token python scripts/chat.py
```

## Results

After 2-3 epochs of QLoRA fine-tuning, the model shows clear behavioral changes:
- Shifted from markdown-heavy, textbook-style answers to warm, conversational tutor responses
- Improved factual grounding on niche topics (e.g., correctly explaining the ReAct framework, which the base model hallucinated)
- Consistent answer structure: direct answer → explanation → example → practical insight

#!/usr/bin/env python3
"""Scrape Wikipedia pages by category -> 01_raw/wikipedia/<slug>.txt

NO recursive subcategory crawling — only pages directly inside the
seed categories listed below. This keeps the data focused and clean.

Usage:
    pip install wikipedia-api tqdm
    python scripts/fetch_wiki.py
"""
import os, re
from pathlib import Path
from tqdm import tqdm
import wikipediaapi

ROOT    = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "01_raw" / "wikipedia"

# ---------------------------------------------------------------------------
# SEED CATEGORIES ONLY — no subcategory recursion
# These are hand-picked to stay focused on ML/AI/DL concepts
# ---------------------------------------------------------------------------
SEED_CATEGORIES = [
    # Core ML algorithms & theory
    "Machine_learning_algorithms",
    "Supervised_learning",
    "Unsupervised_learning",
    "Semisupervised_learning",
    "Reinforcement_learning",
    "Ensemble_learning",
    "Kernel_methods_for_machine_learning",
    "Loss_functions",
    "Computational_learning_theory",
    "Dimension_reduction",
    "Cluster_analysis",
    "Classification_algorithms",
    "Decision_trees",
    "Support_vector_machines",
    "Bayesian_networks",
    "Markov_models",
    "Regression_analysis",

    # Deep learning
    "Artificial_neural_networks",
    "Neural_network_architectures",
    "Deep_learning",
    "Convolutional_neural_networks",
    "Recurrent_neural_networks",
    "Generative_adversarial_networks",
    "Transformer_models",

    # NLP & GenAI
    "Natural_language_processing",
    "Large_language_models",
    "Generative_pre-trained_transformers",
    "Language_modeling",

    # Computer vision (concepts only, not software/people)
    "Object_recognition_and_categorization",
    "Image_segmentation",
    "Feature_detection_(computer_vision)",

    # Optimization
    "Gradient_methods",
]

# Skip pages whose titles contain these — catches biographies,
# software lists, competitions, etc. that slip into concept categories
SKIP_IF_TITLE_CONTAINS = [
    # people / orgs
    "researcher", "scientists", "people", "person", "biography",
    "deepmind", "openai", "google", "microsoft", "meta ",
    # software & tools
    "software", "library", "framework", "toolkit", "package",
    "plugin", "api", "platform",
    # non-technical
    "film", "novel", "book", "fiction", "game", "award",
    "conference", "competition", "regulation", "law", "policy",
    "controversy", "criticism", "death", "military", "war",
    "history of", "list of",
]

BRACES = re.compile(r'\{.*?\}|\}')

def clean(text: str) -> str:
    text = BRACES.sub('', text or '')
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def slug(title: str) -> str:
    return re.sub(r'[^a-zA-Z0-9]+', '_', title).strip('_').lower()[:80]

def should_skip(title: str) -> bool:
    tl = title.lower()
    return any(w in tl for w in SKIP_IF_TITLE_CONTAINS)

def get_pages_in_category(wiki, category_name: str) -> list:
    """Get only the direct page members of a category — no subcats."""
    cat = wiki.page("Category:" + category_name)
    pages = []
    if cat.exists():
        for item in cat.categorymembers.values():
            # skip subcategories entirely
            if not item.title.startswith("Category:"):
                pages.append(item.title)
    return pages

def fetch_page_text(wiki, title: str):
    if should_skip(title):
        return None
    page = wiki.page(title)
    if not page.exists():
        return None

    parts = []
    summary = clean(page.summary)
    if len(summary) > 200:
        parts.append(f"# {title}\n\n{summary}")

    for section in page.sections:
        text = clean(section.text)
        if len(text) > 100:
            parts.append(f"## {section.title}\n\n{text}")

    full = "\n\n".join(parts)
    return full if len(full) > 400 else None

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    wiki = wikipediaapi.Wikipedia(
        user_agent='ML-AI-Tutor-Dataset/1.0 (educational)',
        language='en'
    )

    # collect all page titles from seed categories (no recursion)
    all_titles = []
    print("Collecting pages from seed categories (no subcategory recursion)...")
    for cat in SEED_CATEGORIES:
        pages = get_pages_in_category(wiki, cat)
        print(f"  {cat}: {len(pages)} pages")
        all_titles.extend(pages)

    # deduplicate
    all_titles = list(dict.fromkeys(all_titles))
    print(f"\nTotal unique pages: {len(all_titles)}\n")

    saved = skipped = existing = errors = 0

    for title in tqdm(all_titles, desc="Fetching pages"):
        out_path = OUT_DIR / (slug(title) + ".txt")

        if out_path.exists():
            existing += 1
            continue

        try:
            text = fetch_page_text(wiki, title)
        except Exception as e:
            errors += 1
            print(f"\n  ERROR '{title}': {e}")
            continue

        if text is None:
            skipped += 1
            continue

        out_path.write_text(text, encoding="utf-8")
        saved += 1

    print(f"\n{'='*50}")
    print(f"Done -> {OUT_DIR}")
    print(f"  saved   : {saved}")
    print(f"  skipped : {skipped}  (too thin / filtered)")
    print(f"  existing: {existing} (already on disk)")
    print(f"  errors  : {errors}")
    print(f"\nNext: python scripts/clean_text.py")
    print(f"      python scripts/chunk_text.py")

if __name__ == "__main__":
    main()
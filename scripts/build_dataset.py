#!/usr/bin/env python3
"""Phase 2.4 - filter, dedup, format to ChatML, split -> train.jsonl / val.jsonl"""
import json, re, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / "04_dataset" / "pairs_raw.jsonl"
OUT  = ROOT / "04_dataset"

SYSTEM = ("You are a friendly, knowledgeable tutor for students learning about "
          "AI, machine learning, generative AI, and AI agents. Explain concepts "
          "clearly and accurately, in a warm and encouraging tone, with simple "
          "examples where they help.")

MIN_Q, MIN_A, MAX_A_WORDS = 8, 60, 600
VAL_FRAC = 0.10

def norm(q):
    q = q.lower().strip()
    q = re.sub(r"[^a-z0-9 ]", "", q)
    return re.sub(r"\s+", " ", q)

def leaks(a):                       # answers that reference "the passage/text"
    return bool(re.search(r"\b(the passage|the text|the above|according to the)\b", a.lower()))

def main():
    rows = [json.loads(l) for l in open(RAW, encoding="utf-8")]
    print(f"loaded {len(rows)} raw pairs")

    seen, kept, drop = set(), [], {"short":0,"long":0,"dup":0,"leak":0}
    for r in rows:
        q, a = r.get("question","").strip(), r.get("answer","").strip()
        if len(q) < MIN_Q or len(a) < MIN_A: drop["short"] += 1; continue
        if len(a.split()) > MAX_A_WORDS:     drop["long"]  += 1; continue
        if leaks(a):                          drop["leak"]  += 1; continue
        key = norm(q)
        if key in seen:                       drop["dup"]   += 1; continue
        seen.add(key)
        kept.append(r)

    print(f"kept {len(kept)} | dropped {drop}")

    # balance report
    import collections
    print("per pillar:", dict(collections.Counter(r["pillar"] for r in kept)))

    random.Random(13).shuffle(kept)
    cut = int(len(kept) * (1 - VAL_FRAC))
    splits = {"train": kept[:cut], "val": kept[cut:]}

    for name, items in splits.items():
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in items:
                rec = {"messages": [
                    {"role": "system",    "content": SYSTEM},
                    {"role": "user",      "content": r["question"]},
                    {"role": "assistant", "content": r["answer"]}]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  wrote {name}.jsonl  ({len(items)})")

if __name__ == "__main__":
    main()

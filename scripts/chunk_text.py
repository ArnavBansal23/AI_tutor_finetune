#!/usr/bin/env python3
"""Phase 2.2 - chunk clean text into one-idea passages -> 03_chunks/chunks.jsonl"""
import csv, json, re
from pathlib import Path

ROOT     = Path(__file__).resolve().parent.parent
CLEAN    = ROOT / "02_clean"
OUT_DIR  = ROOT / "03_chunks"
MANIFEST = ROOT / "00_sources.csv"

TARGET_WORDS, MAX_WORDS, MIN_WORDS = 500, 800, 120

def load_titles():
    t = {}
    if MANIFEST.exists():
        for r in csv.DictReader(open(MANIFEST, encoding="utf-8")):
            t[r["id"].strip()] = r["title"].strip()
    return t

def wc(s): return len(s.split())

def split_long(p):                       # break an over-long paragraph on sentences
    sents = re.split(r"(?<=[.!?])\s+", p)
    out, cur = [], []
    for s in sents:
        cur.append(s)
        if wc(" ".join(cur)) >= TARGET_WORDS:
            out.append(" ".join(cur)); cur = []
    if cur: out.append(" ".join(cur))
    return out

def chunk(text):
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units = []
    for p in paras:
        units.extend(split_long(p) if wc(p) > MAX_WORDS else [p])
    chunks, cur = [], []
    for u in units:
        if cur and wc(" ".join(cur)) + wc(u) > MAX_WORDS:
            chunks.append("\n\n".join(cur)); cur = []
        cur.append(u)
        if wc(" ".join(cur)) >= TARGET_WORDS:
            chunks.append("\n\n".join(cur)); cur = []
    if cur:
        tail = "\n\n".join(cur)
        if wc(tail) < MIN_WORDS and chunks:
            chunks[-1] += "\n\n" + tail
        else:
            chunks.append(tail)
    return chunks

def main():
    titles = load_titles()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "chunks.jsonl"
    pillars, srcs, n = {}, {}, 0
    with open(out_path, "w", encoding="utf-8") as out:
        for f in sorted(CLEAN.rglob("*.txt")):
            pillar = f.parent.name
            sid = f.stem.split("_")[0]
            text = f.read_text(encoding="utf-8", errors="ignore")
            for i, ch in enumerate(chunk(text)):
                out.write(json.dumps({
                    "chunk_id": f"{f.stem}__{i:03d}", "source_id": sid,
                    "pillar": pillar, "title": titles.get(sid, f.stem),
                    "words": wc(ch), "text": ch}, ensure_ascii=False) + "\n")
                n += 1
                pillars[pillar] = pillars.get(pillar, 0) + 1
                srcs[f.stem] = srcs.get(f.stem, 0) + 1
    print(f"{n} chunks -> {out_path}\n\nChunks per pillar:")
    for p, c in sorted(pillars.items(), key=lambda x: -x[1]):
        print(f"  {c:>5}  {p}")
    print("\nHeaviest sources:")
    for s, c in sorted(srcs.items(), key=lambda x: -x[1])[:10]:
        print(f"  {c:>4}  {s}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Phase 2.3 - generate balanced Q&A pairs from chunks via a teacher LLM."""
import os, json, re, time, random
from pathlib import Path
import requests

ROOT   = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "03_chunks" / "chunks.jsonl"
OUT    = ROOT / "04_dataset" / "pairs_raw.jsonl"

BASE  = os.environ.get("GEN_BASE_URL", "http://localhost:8088/v1").rstrip("/")
MODEL = os.environ.get("GEN_MODEL", "gemma-4-26b")
KEY   = os.environ.get("GEN_API_KEY", "EMPTY")
PPC   = int(os.environ.get("PAIRS_PER_CHUNK", "3"))
CPP   = int(os.environ.get("CHUNKS_PER_PILLAR", "80"))

# Bad chunk patterns - these produce useless pairs
BAD_TITLE_PATTERNS = [
    "quiz", "conclusion", "exam", "summary",
    "putting it all together", "basic usage completed",
    "end-of-chapter", "quick quiz", "exam time",
    "congratulations", "what's next", "further reading"
]

def is_bad_chunk(ch):
    title_lower = ch["title"].lower()
    if any(p in title_lower for p in BAD_TITLE_PATTERNS):
        return True
    if ch["words"] < 150:
        return True
    return False

SYS = """You are an expert ML/AI educator creating high-quality training data for an AI tutor.
Your job is to write question-answer pairs that teach students deeply and clearly.

CRITICAL RULES FOR ANSWERS:
- Every answer MUST be 5-8 sentences minimum. Never write a short answer.
- Structure every answer as: (1) direct answer, (2) explain the mechanism or reasoning behind it, (3) give a concrete example or analogy, (4) mention a practical implication or related insight.
- Write like a patient, knowledgeable tutor talking to a curious student — warm, clear, never terse.
- Never say "Great question!" or use filler phrases.
- Never reference "the passage" or "the text". You are a tutor speaking directly.
- Ground answers ONLY in facts from the passage. Do not hallucinate."""

USER_TMPL = """Topic area: {pillar}
Source: {title}

From the passage below, write {n} DISTINCT question-answer pairs a student might ask their AI tutor.

Question variety (use all types across the {n} pairs):
- A "what is" definition question
- A "how does it work" mechanism question  
- A "what is the difference between X and Y" comparison question
- A "can you give me an example" or "walk me through" question

Answer requirements (NON-NEGOTIABLE):
- Minimum 5 sentences per answer — if your answer is shorter, expand it
- Start with a direct answer to the question
- Then explain WHY or HOW in detail
- Then give a concrete example (real numbers, real names, real scenarios when possible)
- End with a practical tip or related insight the student should know
- Warm, conversational tutor tone throughout

Return ONLY a JSON array, no prose, no markdown fences:
[{{"question": "...", "answer": "..."}}]

PASSAGE:
{chunk}"""

def call(messages, retries=3):
    url = f"{BASE}/chat/completions"
    body = {"model": MODEL, "messages": messages, "temperature": 0.7, "max_tokens": 1800}
    h = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    for a in range(retries):
        try:
            r = requests.post(url, json=body, headers=h, timeout=120)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            if a == retries - 1:
                print(f"    call failed: {e}"); return None
            time.sleep(2 * (a + 1))

def parse_pairs(text):
    if not text: return []
    text = text.strip().strip("`")
    i, j = text.find("["), text.rfind("]")
    if i == -1 or j == -1: return []
    try:
        arr = json.loads(text[i:j+1])
    except Exception:
        return []
    out = []
    for x in arr:
        if isinstance(x, dict):
            q   = str(x.get("question", "")).strip()
            ans = str(x.get("answer", "")).strip()
            # enforce minimum answer length — 60 words
            if len(q) > 8 and len(ans.split()) >= 60:
                out.append({"question": q, "answer": ans})
            elif len(q) > 8 and len(ans.split()) < 60:
                print(f"    dropped short answer ({len(ans.split())} words): {q[:60]}")
    return out

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(CHUNKS, encoding="utf-8")]

    # filter bad chunks before anything
    rows = [r for r in rows if not is_bad_chunk(r)]
    print(f"After filtering bad chunks: {len(rows)} remaining")

    by_pillar = {}
    for r in rows: by_pillar.setdefault(r["pillar"], []).append(r)

    done = set()
    if OUT.exists():
        for l in open(OUT, encoding="utf-8"):
            try: done.add(json.loads(l)["chunk_id"])
            except Exception: pass
        print(f"resuming: {len(done)} chunks already done")

    work = []
    for pillar, items in by_pillar.items():
        random.Random(42).shuffle(items)
        work += items[:CPP]
    random.Random(7).shuffle(work)

    print(f"teacher={MODEL} @ {BASE}  | {len(work)} chunks | {PPC} pairs each\n")
    counts, fout = {}, open(OUT, "a", encoding="utf-8")
    for n, ch in enumerate(work, 1):
        if ch["chunk_id"] in done: continue
        msgs = [{"role": "system", "content": SYS},
                {"role": "user",   "content": USER_TMPL.format(
                    pillar=ch["pillar"], title=ch["title"],
                    n=PPC, chunk=ch["text"])}]
        pairs = parse_pairs(call(msgs))
        for p in pairs:
            p.update({"pillar": ch["pillar"], "source_id": ch["source_id"],
                      "chunk_id": ch["chunk_id"], "title": ch["title"]})
            fout.write(json.dumps(p, ensure_ascii=False) + "\n")
        fout.flush()
        counts[ch["pillar"]] = counts.get(ch["pillar"], 0) + len(pairs)
        if n % 10 == 0 or n == len(work):
            print(f"  {n}/{len(work)}  " +
                  "  ".join(f"{k}:{v}" for k, v in sorted(counts.items())))
    fout.close()
    print(f"\nDone -> {OUT}")

if __name__ == "__main__":
    main()
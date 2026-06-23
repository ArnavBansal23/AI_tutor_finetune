#!/usr/bin/env python3
"""Smoke test for generate_pairs.py changes — run on a handful of chunks
before committing the full ~320-chunk batch.

Usage:
    GEN_BASE_URL=... GEN_MODEL=... python3 test_generate_pairs.py
"""
import os, json, time
from pathlib import Path
import requests

ROOT   = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "03_chunks" / "chunks.jsonl"

BASE  = os.environ.get("GEN_BASE_URL", "http://localhost:8088/v1").rstrip("/")
MODEL = os.environ.get("GEN_MODEL", "gemma-4-26b")
KEY   = os.environ.get("GEN_API_KEY", "EMPTY")
PPC   = int(os.environ.get("PAIRS_PER_CHUNK", "3"))
TEMP  = float(os.environ.get("TEST_TEMP", "0.5"))
N_TEST = int(os.environ.get("N_TEST", "5"))  # how many chunks to sample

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

Return ONLY a valid JSON object with a single key "pairs" containing the array. No prose, no markdown fences:
{{"pairs": [{{"question": "...", "answer": "..."}}]}}

PASSAGE:
{chunk}"""


def call(messages):
    url = f"{BASE}/chat/completions"
    body = {
        "model": MODEL,
        "messages": messages,
        "temperature": TEMP,
        "max_tokens": 1800,
        "response_format": {"type": "json_object"},
    }
    h = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    t0 = time.time()
    r = requests.post(url, json=body, headers=h, timeout=120)
    elapsed = time.time() - t0
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"], elapsed


def main():
    rows = [json.loads(l) for l in open(CHUNKS, encoding="utf-8")]
    rows = [r for r in rows if r["words"] >= 150]
    sample = rows[:N_TEST]

    print(f"Testing {len(sample)} chunks | model={MODEL} | temp={TEMP} | response_format=json_object\n")

    total_pairs, total_dropped, json_failures = 0, 0, 0

    for i, ch in enumerate(sample, 1):
        msgs = [{"role": "system", "content": SYS},
                {"role": "user", "content": USER_TMPL.format(
                    pillar=ch["pillar"], title=ch["title"], n=PPC, chunk=ch["text"])}]
        try:
            raw, elapsed = call(msgs)
        except Exception as e:
            print(f"[{i}] HTTP/call error: {e}")
            json_failures += 1
            continue

        # 1. Is it valid JSON at all?
        try:
            data = json.loads(raw)
        except Exception as e:
            print(f"[{i}] INVALID JSON ({elapsed:.1f}s): {e}")
            print(f"     raw[:200] = {raw[:200]!r}")
            json_failures += 1
            continue

        # 2. Does it have the expected "pairs" key?
        pairs = data.get("pairs") if isinstance(data, dict) else None
        if pairs is None:
            print(f"[{i}] JSON valid but no 'pairs' key. Top-level keys: {list(data.keys()) if isinstance(data, dict) else type(data)}")
            json_failures += 1
            continue

        # 3. Check each pair against the 60-word minimum + question types
        kept, dropped = 0, 0
        for p in pairs:
            q = str(p.get("question", "")).strip()
            a = str(p.get("answer", "")).strip()
            wc = len(a.split())
            if len(q) > 8 and wc >= 60:
                kept += 1
            else:
                dropped += 1

        total_pairs += kept
        total_dropped += dropped
        print(f"[{i}] OK ({elapsed:.1f}s) -> {len(pairs)} pairs returned, {kept} kept, {dropped} dropped (short)")
        for p in pairs:
            print(f"      Q: {p.get('question','')[:90]}")

    print("\n--- Summary ---")
    print(f"Chunks tested:     {len(sample)}")
    print(f"JSON/schema fails: {json_failures}")
    print(f"Pairs kept:        {total_pairs}")
    print(f"Pairs dropped:     {total_dropped}")
    if json_failures == 0:
        print("\n✅ response_format honored, schema correct — safe to run full batch.")
    else:
        print("\n⚠️  response_format may not be honored by this server, or schema mismatch — investigate before full run.")


if __name__ == "__main__":
    main()
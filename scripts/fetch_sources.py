#!/usr/bin/env python3
"""Download every source in 00_sources.csv into 01_raw/<pillar>/."""
import csv, re
from pathlib import Path
import requests

ROOT     = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "00_sources.csv"
RAW      = ROOT / "01_raw"
HEADERS  = {"User-Agent": "Mozilla/5.0 (edu-finetune dataset builder)"}

def slug(s):
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s[:50] or "doc"

def main():
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    print(f"{len(rows)} sources in manifest\n")
    ok = fail = 0
    for r in rows:
        pillar = r["pillar"].strip()
        ext    = (r["type"].strip().lower() or "html")
        name   = f"{r['id'].strip()}_{slug(r['title'])}.{ext}"
        out_dir = RAW / pillar
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / name
        if out.exists():
            print(f"  skip (exists): {pillar}/{out.name}"); ok += 1; continue
        try:
            resp = requests.get(r["url"].strip(), headers=HEADERS,
                                timeout=60, allow_redirects=True)
            resp.raise_for_status()
            out.write_bytes(resp.content)
            print(f"  ok   [{pillar}] {out.name}  ({len(resp.content)//1024} KB)")
            ok += 1
        except Exception as e:
            print(f"  FAIL [{pillar}] {r['url']}  -> {e}")
            fail += 1
    print(f"\nDone. {ok} ok, {fail} failed. Files in {RAW}")

if __name__ == "__main__":
    main()

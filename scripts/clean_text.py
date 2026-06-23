#!/usr/bin/env python3
"""Phase 2.1 - extract clean teaching text from 01_raw/ into 02_clean/."""
import re
from pathlib import Path
import fitz                 # PyMuPDF, for PDFs
import trafilatura          # strips nav/boilerplate from HTML

ROOT, RAW, CLEAN = (Path(__file__).resolve().parent.parent,) * 3
RAW   = ROOT / "01_raw"
CLEAN = ROOT / "02_clean"
MIN_CHARS = 500

def squeeze(t):
    t = (t or "").replace("\r", "")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

def from_pdf(p):
    return squeeze("\n".join(pg.get_text() for pg in fitz.open(p)))

def from_html(p):
    html = p.read_text(encoding="utf-8", errors="ignore")
    return squeeze(trafilatura.extract(
        html, include_comments=False, include_tables=True, favor_recall=True))

def from_text(p):
    return squeeze(p.read_text(encoding="utf-8", errors="ignore"))

H = {".pdf": from_pdf, ".html": from_html, ".htm": from_html,
     ".md": from_text, ".txt": from_text}

def main():
    files = sorted(f for f in RAW.rglob("*") if f.is_file())
    print(f"{len(files)} files to clean\n")
    flags = []
    skipped = 0
    for f in files:
        fn = H.get(f.suffix.lower())
        if not fn:
            print(f"  skip (type): {f.name}"); continue

        out_dir = CLEAN / f.parent.name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / (f.stem + ".txt")

        # skip already-cleaned files
        if out_path.exists():
            skipped += 1
            continue

        try:
            text = fn(f)
        except Exception as e:
            print(f"  FAIL {f.name} -> {e}"); flags.append(f.name); continue

        out_path.write_text(text, encoding="utf-8")
        n = len(text); low = n < MIN_CHARS
        if low: flags.append(f.name)
        print(f"  {n:>7} chars  [{f.parent.name}] {f.stem}.txt{'  <-- LOW' if low else ''}")

    print(f"\nDone -> {CLEAN}")
    print(f"Skipped {skipped} already-cleaned files")
    if flags:
        print(f"\nReview these {len(flags)} (short/failed):")
        for x in flags: print("   -", x)

if __name__ == "__main__":
    main()
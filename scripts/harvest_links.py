#!/usr/bin/env python3
"""Read an index/TOC page and emit manifest-ready CSV rows for its sub-pages.

Usage:
  python scripts/harvest_links.py <index_url> <url_prefix> <pillar> <start_id> [license]

It keeps only links whose resolved URL starts with <url_prefix>, so you scope
it to exactly the section you want. Output is CSV rows -> review, prune, append.
"""
import sys, csv, re
from urllib.parse import urljoin, urldefrag
import requests
from bs4 import BeautifulSoup

def main():
    if len(sys.argv) < 5:
        print(__doc__); sys.exit(1)
    index_url, prefix, pillar, start_id = sys.argv[1:5]
    license = sys.argv[5] if len(sys.argv) > 5 else "see-source"
    start_id = int(start_id)

    html = requests.get(index_url, headers={"User-Agent": "Mozilla/5.0"},
                        timeout=60).text
    soup = BeautifulSoup(html, "html.parser")

    seen, rows = set(), []
    for a in soup.find_all("a", href=True):
        url = urldefrag(urljoin(index_url, a["href"]))[0]   # absolute, no #frag
        if not url.startswith(prefix):
            continue
        if url.rstrip("/").endswith("index.html") or url == index_url:
            continue
        if url in seen:
            continue
        seen.add(url)
        title = re.sub(r"\s+", " ", a.get_text()).strip().replace(",", "")
        title = re.sub(r"^[\d.]+\s*", "", title)            # drop "1.4." prefix
        if not title:
            continue
        rows.append((pillar, title, url, "html", license))

    w = csv.writer(sys.stdout)
    for i, (pillar, title, url, typ, lic) in enumerate(rows, start=start_id):
        w.writerow([i, pillar, title, url, typ, lic])
    sys.stderr.write(f"\n# {len(rows)} candidate links found from {index_url}\n")

if __name__ == "__main__":
    main()

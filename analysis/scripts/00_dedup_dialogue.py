#!/usr/bin/env python3
"""Repair (not delete) the duplicate-id problem in freshair_data/dialogue.jsonl.

Audit result (2026-08-16): there are NO true duplicate episodes in the corpus
(no same-id-same-date pairs, no identical turn payloads, duplicate_of is null
on every record). The "duplicate ids" were 95 records with id=null, all real,
distinct episodes (73 dates, 79 guests) that the scraper failed to key. The
pipeline silently grouped them under one None episode.

This script gives every record a stable unique id:
  1. keep the existing id when present
  2. recover it from the NPR URL path segment (e.g. 'g-s1-2032') when null
  3. fall back to the URL slug, then to 'noid-<n>'
Collisions get a '~2', '~3' suffix (none known). Turns and all other fields
are untouched. Writes freshair_data/dialogue_clean.jsonl; the original file is
never modified.

Usage: python3 analysis/scripts/00_dedup_dialogue.py
"""

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "freshair_data" / "dialogue.jsonl"
OUT = ROOT / "freshair_data" / "dialogue_clean.jsonl"

NPR_ID = re.compile(r"/([a-z0-9]+-s?1-\d+)/", re.I)   # nx-s1-123 / g-s1-2032


def recover_id(rec, ordinal):
    url = (rec.get("url") or "").strip()
    m = NPR_ID.search(url)
    if m:
        return m.group(1), "url-id"
    slug = url.rstrip("/").split("/")[-1] if url else ""
    if slug:
        return slug, "url-slug"
    return f"noid-{ordinal}", "synthetic"


def main():
    seen = Counter()
    out = []
    fixed = Counter()
    for n, line in enumerate(open(SRC)):
        rec = json.loads(line)
        rid = rec.get("id")
        if not rid:
            rid, how = recover_id(rec, n)
            fixed[how] += 1
        key = rid
        i = 2
        while key in seen:          # safety: guarantee global uniqueness
            key = f"{rid}~{i}"
            i += 1
        seen[key] += 1
        rec["id"] = key
        out.append(rec)

    assert len(out) == 1916, len(out)
    assert len(seen) == len(out), "id collision survived suffixing"
    assert all(r["id"] for r in out)

    with_turns = sum(1 for r in out if r.get("turns"))
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"wrote {OUT}")
    print(f"records: {len(out)} (unchanged), with turns: {with_turns} (unchanged)")
    print(f"null ids repaired: {sum(fixed.values())} ({dict(fixed)})")
    print("all ids unique and non-null: True")


if __name__ == "__main__":
    main()

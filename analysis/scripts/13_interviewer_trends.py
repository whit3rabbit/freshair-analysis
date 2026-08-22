#!/usr/bin/env python3
"""Phase 13: per-year interviewer aggregates for the corpus explorer.

The final training dataset (analysis/data/freshair_training_dialogue_acts.jsonl,
~146 MB) is far too large to ship to a browser, so this reduces it to one small
JSON of per-year aggregates over Terry's responses:

  docs/data/interviewer_trends.json
    { "years": [ { year, n_responses, role_shares, flag_rates,
                   dialogue_act_fractions, median_word_count,
                   insight_fraction }, ... ],
      "overall": { ... same fields, whole corpus ... },
      "source": ..., "generated": ... }

Rows whose Y_interviewer is null (no GROSS response was matched) are skipped —
they carry no interviewer behavior. dialogue_act_fractions and insight_fraction
only exist on rows where phase 6 found a dialogue-act match
(Y_interviewer._dialogue_acts_verified), so those two are averaged over that
subset and the subset size is reported as n_dialogue_acts.

Usage: python3 analysis/scripts/13_interviewer_trends.py
Reads:  analysis/data/freshair_training_dialogue_acts.jsonl
Writes: docs/data/interviewer_trends.json  (stdlib only, streams line by line)
"""

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "analysis" / "data" / "freshair_training_dialogue_acts.jsonl"
OUT = ROOT / "docs" / "data" / "interviewer_trends.json"

# Fixed key order so the front end's stack order and colors are stable even if
# a year happens to contain zero of some category.
ROLES = ("question", "statement", "probe", "backchannel", "clip_setup")
FLAGS = ("has_question", "hedge", "pivot", "empathy")
ACTS = ("question", "statement", "probe", "answer", "backchannel", "other")


def blank():
    return {
        "n": 0,
        "roles": defaultdict(int),
        "flags": defaultdict(int),
        "wc": [],
        "n_da": 0,
        "acts": defaultdict(float),
        "insight": 0.0,
    }


def add(bucket, y):
    bucket["n"] += 1
    role = y.get("interviewer_role")
    if role:
        bucket["roles"][role] += 1
    for f in FLAGS:
        if y.get("interviewer_" + f):
            bucket["flags"][f] += 1
    wc = y.get("interviewer_word_count")
    if isinstance(wc, (int, float)):
        bucket["wc"].append(wc)
    if y.get("_dialogue_acts_verified"):
        bucket["n_da"] += 1
        for act, frac in (y.get("interviewer_dialogue_act_fractions") or {}).items():
            bucket["acts"][act] += frac
        bucket["insight"] += y.get("interviewer_insight_fraction") or 0.0


def summarize(b):
    n = b["n"] or 1
    n_da = b["n_da"] or 1
    role_tot = sum(b["roles"].values()) or 1
    return {
        "n_responses": b["n"],
        "n_dialogue_acts": b["n_da"],
        "role_shares": {r: round(b["roles"].get(r, 0) / role_tot, 4) for r in ROLES},
        "flag_rates": {f: round(b["flags"].get(f, 0) / n, 4) for f in FLAGS},
        "dialogue_act_fractions": {a: round(b["acts"].get(a, 0.0) / n_da, 4) for a in ACTS},
        "median_word_count": round(median(b["wc"]), 1) if b["wc"] else None,
        "insight_fraction": round(b["insight"] / n_da, 4),
    }


def main():
    if not SRC.exists():
        raise SystemExit(f"missing {SRC} — run phases 4-6 first")

    by_year = defaultdict(blank)
    overall = blank()
    skipped = 0

    with open(SRC) as f:
        for line in f:
            rec = json.loads(line)
            y = rec.get("Y_interviewer")
            if not y:
                skipped += 1
                continue
            year = (rec.get("meta", {}).get("date") or "")[:4]
            if len(year) != 4:
                skipped += 1
                continue
            add(by_year[year], y)
            add(overall, y)

    years = [{"year": yr, **summarize(by_year[yr])} for yr in sorted(by_year)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "source": SRC.name,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "unit": "one interviewer response (guest-run exchange with a matched GROSS turn)",
        "notes": {
            "role_shares": "share of responses per classify_role() label",
            "flag_rates": "share of responses carrying each marker; empathy base rate is ~1.4% corpus-wide",
            "dialogue_act_fractions": "mean per-response sentence-level act mix (phase 6 matched rows only)",
        },
        "overall": summarize(overall),
        "years": years,
    }, indent=1))

    print(f"wrote {OUT}  ({OUT.stat().st_size / 1024:.0f} KB)")
    print(f"responses: {overall['n']:,}  with dialogue acts: {overall['n_da']:,}  skipped rows: {skipped:,}")
    print(f"years: {years[0]['year']}–{years[-1]['year']}")


if __name__ == "__main__":
    main()

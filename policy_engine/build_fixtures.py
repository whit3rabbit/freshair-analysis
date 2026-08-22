#!/usr/bin/env python3
"""Build test fixtures from the original corpus.

Samples real guest runs (text capped at 60 words for fixture size; the text is
test data, never printed in full by the suite) and joins each with its measured
GoEmotions vector from analysis/data/model_emotions.jsonl, so the engine test
loop needs no model inference. Expected situations are recomputed from the
truncated text + checkpoint emotions, keeping ground truth self-consistent.

Usage: python3 policy_engine/build_fixtures.py   (from repo root)
Writes policy_engine/fixtures_corpus.json.
"""

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import engine

_spec = importlib.util.spec_from_file_location(
    "model_emotions", ROOT / "analysis" / "scripts" / "04_model_emotions.py")
me = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(me)

OUT = HERE / "fixtures_corpus.json"
PER_SITUATION = 8          # corpus cases per situation
TEXT_CAP_WORDS = 60

SYNTHETIC = [
    # (text, hand-assigned register vector, expected situation)
    ("I was terrified the whole time. I couldn't sleep, I kept thinking they'd come back.",
     {"fear": 0.9}, "express_fear"),
    ("My mother died last spring and I still can't talk about it without stopping.",
     {"sadness": 0.85}, "express_sadness"),
    ("God, it's embarrassing to hear that played back.",
     {"embarrassment": 0.8}, "express_embarrassment"),
    ("I'm so grateful you had me on, this has meant everything.",
     {"gratitude": 0.9}, "gratitude_or_close"),
    ("It was the best night of my life, we were all screaming.",
     {"joy": 0.8}, "express_joy"),
    ("So then the parrot learned to swear at the landlord.",
     {"amusement": 0.85}, "express_amusement"),
    ("I'd rather not talk about that, if that's OK.",
     {}, "guarded"),
    ("That's not what I said. I never claimed the study was fraudulent.",
     {}, "steady"),
    ("The book describes the violence that destroyed the village, street by street.",
     {}, "heavy_topic"),
    ("We started the company in 2016 in a garage with two laptops.",
     {}, "default"),
]


def main():
    emotions_by_key = {}
    with open(ROOT / "analysis" / "data" / "model_emotions.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            emotions_by_key[rec["key"]] = rec["emotions"]

    buckets = defaultdict(list)
    for rec in me.iter_runs():
        emos = emotions_by_key.get(rec["key"])
        if emos is None:
            continue
        text = " ".join(rec["text_head"].split()[:TEXT_CAP_WORDS])
        situation = engine.classify(
            engine.mood.run_states([text]), emos, rec["pos"])
        buckets[situation].append({
            "key": rec["key"],
            "text": text,
            "states": sorted(engine.mood.run_states([text])),
            "emotions": emos,
            "pos": rec["pos"],
            "expected_situation": situation,
        })

    cases = []
    counts = {}
    for situation, pool in sorted(buckets.items()):
        # spread the sample across the pool for variety
        step = max(1, len(pool) // PER_SITUATION)
        picked = pool[::step][:PER_SITUATION]
        counts[situation] = {"pool": len(pool), "picked": len(picked)}
        cases.extend(picked)

    for i, (text, emotions, expected) in enumerate(SYNTHETIC):
        cases.append({"key": f"synthetic:{i}", "text": text, "states": [],
                      "emotions": emotions, "pos": None,
                      "expected_situation": expected})

    OUT.write_text(json.dumps(
        {"meta": {"corpus_counts": counts,
                  "total_cases": len(cases),
                  "note": "text capped at 60 words; situations recomputed on capped text"},
         "cases": cases}, indent=1, ensure_ascii=False))
    print("wrote", OUT)
    for s, c in sorted(counts.items()):
        print(f"  {s:22s} pool {c['pool']:6d} picked {c['picked']}")
    print(f"  {'synthetic':22s} picked {len(SYNTHETIC)}")
    print("situation spread in fixture set:",
          dict(Counter(c["expected_situation"] for c in cases)))


if __name__ == "__main__":
    main()

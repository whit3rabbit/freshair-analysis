#!/usr/bin/env python3
"""
Phase 10c: Merge MiniMax dialogue-act + insight labels into the training dataset.

Reads:
  - analysis/data/freshair_training_verified.jsonl  (09c's emotion-verified dataset)
  - analysis/data/dialogue_act_labels/*.jsonl        (10b's MiniMax-labeled turns)

Writes:
  - analysis/data/freshair_training_dialogue_acts.jsonl

What gets added per sample:
  - X: aggregated dialogue-act fractions + insight flags for the guest run's own
    sentences (looked up by "{episode_id}_{run_index}", same key 08 already
    uses for that run's first GUEST turn).
  - Y_interviewer (only if not null): aggregated dialogue-act fractions + insight
    flags for the paired interviewer response turn, found via the guest record's
    paired_interviewer_turn_index (set by 10_build_dialogue_act_batches.py).
  - Y_interviewee is untouched — out of scope for this merge.

Unmatched samples get only `_dialogue_acts_verified: False` (no placeholder
aggregate fields), matching 09c's existing convention for unmatched samples so
"unmatched" stays distinguishable from "measured 0%".

Usage:
  python3 10c_merge_dialogue_acts.py                    # full merge
  DIALOGUE_ACT_LIMIT=10 python3 10c_merge_dialogue_acts.py   # smoke test
"""

import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, Optional

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent.resolve()
PROJ_DIR = SCRIPT_DIR.parent.parent
DATA_DIR = PROJ_DIR / "analysis" / "data"

SRC_DATASET = DATA_DIR / "freshair_training_verified.jsonl"
LABELS_DIR = DATA_DIR / "dialogue_act_labels"
OUT_DATASET = DATA_DIR / "freshair_training_dialogue_acts.jsonl"

DIALOGUE_ACT_CATS = ["question", "probe", "answer", "statement", "backchannel", "other"]


def aggregate(sentences):
    """Aggregate a turn's labeled sentences into dialogue-act fractions + insight
    stats. Returns None if there are no labeled sentences (caller treats as
    "not matched")."""
    n = len(sentences)
    if n == 0:
        return None
    counts = Counter(s.get("dialogue_act", "statement") for s in sentences)
    fractions = {cat: round(counts.get(cat, 0) / n, 4) for cat in DIALOGUE_ACT_CATS}
    has_insight = any(s.get("is_insight") for s in sentences)
    insight_fraction = round(sum(1 for s in sentences if s.get("is_insight")) / n, 4)
    return fractions, has_insight, insight_fraction, n


def load_dialogue_act_lookup(limit: Optional[int] = None) -> Dict[str, dict]:
    """Load all dialogue_act_labels/*.jsonl into a flat lookup.
    Returns: {transcript_id: labeled_turn_record}"""
    labels_dir = Path(LABELS_DIR)
    if not labels_dir.exists():
        print(f"WARNING: {labels_dir} not found — no dialogue-act labels will be applied")
        return {}

    lookup: Dict[str, dict] = {}
    episode_files = sorted(labels_dir.glob("*.jsonl"))
    if limit:
        episode_files = episode_files[:limit]

    for ep_file in episode_files:
        for line in ep_file.read_text().splitlines():
            rec = json.loads(line)
            tid = rec.get("transcript_id")
            if tid:
                lookup[tid] = rec

    return lookup


def merge_sample(sample: dict, lookup: Dict[str, dict]) -> dict:
    merged = json.loads(json.dumps(sample))  # deep copy

    meta = merged.get("meta", {})
    episode_id = meta.get("episode_id", "")
    run_index = meta.get("run_index")
    guest_tid = f"{episode_id}_{run_index}" if episode_id and run_index is not None else None
    guest_rec = lookup.get(guest_tid) if guest_tid else None

    if "X" not in merged:
        merged["X"] = {}

    guest_agg = aggregate(guest_rec.get("sentences", [])) if guest_rec else None
    if guest_agg:
        fractions, has_insight, insight_fraction, n = guest_agg
        merged["X"]["guest_dialogue_act_fractions"] = fractions
        merged["X"]["guest_has_insight"] = has_insight
        merged["X"]["guest_insight_fraction"] = insight_fraction
        merged["X"]["guest_n_sentences"] = n
        merged["X"]["_dialogue_acts_verified"] = True
    else:
        merged["X"]["_dialogue_acts_verified"] = False

    y_int = merged.get("Y_interviewer")
    if y_int is not None:
        interviewer_rec = None
        if guest_rec is not None:
            interviewer_idx = guest_rec.get("paired_interviewer_turn_index")
            if interviewer_idx is not None:
                interviewer_tid = f"{episode_id}_{interviewer_idx}"
                interviewer_rec = lookup.get(interviewer_tid)

        interviewer_agg = aggregate(interviewer_rec.get("sentences", [])) if interviewer_rec else None
        if interviewer_agg:
            fractions, has_insight, insight_fraction, n = interviewer_agg
            y_int["interviewer_dialogue_act_fractions"] = fractions
            y_int["interviewer_has_insight"] = has_insight
            y_int["interviewer_insight_fraction"] = insight_fraction
            y_int["interviewer_n_sentences"] = n
            y_int["_dialogue_acts_verified"] = True
        else:
            y_int["_dialogue_acts_verified"] = False

    return merged


def main():
    limit_env = os.environ.get("DIALOGUE_ACT_LIMIT", "")
    limit: Optional[int] = int(limit_env) if limit_env.isdigit() else None

    print(f"Loading dialogue-act labels from {LABELS_DIR} …")
    lookup = load_dialogue_act_lookup(limit=limit)
    print(f"  → {len(lookup)} labeled turn records loaded")

    src_count = sum(1 for _ in open(SRC_DATASET))
    print(f"Merging into {SRC_DATASET} ({src_count:,} samples) …")

    total = 0
    verified_count = 0
    unchanged_count = 0

    with open(OUT_DATASET, "w") as fout:
        for line_idx, line in enumerate(open(SRC_DATASET)):
            if limit and line_idx >= limit:
                break
            sample = json.loads(line)
            merged = merge_sample(sample, lookup)
            fout.write(json.dumps(merged, ensure_ascii=False) + "\n")
            total += 1
            if merged["X"].get("_dialogue_acts_verified"):
                verified_count += 1
            else:
                unchanged_count += 1

            if total % 5000 == 0:
                print(f"  → {total:,} samples processed, {verified_count:,} verified …")

    print(f"\nDone. {total:,} samples — {verified_count:,} verified, {unchanged_count:,} unchanged")
    print(f"Output: {OUT_DATASET}")


if __name__ == "__main__":
    main()
